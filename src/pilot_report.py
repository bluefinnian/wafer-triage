"""One command for a fab: score a folder of its own wafer files, on its own computer, and write a short report that is
safe to send. The report holds counts and a list of cases where the engineers disagreed with the tool. It holds no wafer
maps, no die counts or yield, no bins, no dates and no real lot, wafer, product, tester or file names.

    python src/pilot_report.py FOLDER

Reads every STDF, E142, CSV and .npz file under FOLDER (also gzipped) and writes FOLDER/wafer_triage_report/:
  send/pilot_report.html     the report; open it, read it, then decide whether to send it
  send/pilot_report.csv      the same counts as a table
  engineer_calls.csv         one row per wafer, to fill in what your engineers decided; then run the same command again
  keep_private/              real names behind the report's codes, every wafer's call, files that could not be read

Nothing is sent anywhere, the input files are not changed, and the trend history database is not touched.
Per-product settings are read from WT_PRODUCT_CONFIG and good bins from WT_GOOD_BINS, as in the rest of the tool."""
import argparse, collections, csv, gzip, html, math, os, re, shutil, sys, tempfile, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# One thread is as fast on batches this small, and leaves the rest of the fab's computer free. Must be set before NumPy loads.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(_v, "1")
import trends, triage_service as ts
from fab_io import read_any
from product_config import LEVELS
from table_text import read_rows

OUT_NAME, CALLS_NAME = "wafer_triage_report", "engineer_calls.csv"
TARGET_CAUGHT, TARGET_FALSE = 0.98, 0.10     # success measures suggested in the pilot proposal
MAX_CASES = 200                              # cases listed in the report; all of them are in keep_private/


# ---------------------------------------------------------------- what the engineers decided
def _squash(s): return re.sub(r"[^a-z0-9]", "", s.lower())


PASS = {_squash(w) for w in ("pass", "passed", "ok", "okay", "good", "none", "no pattern", "clean", "normal", "release", "released", "accept", "accepted")}
FLAG = {_squash(w) for w in ("flag", "flagged", "hold", "held", "scrap", "scrapped", "reject", "rejected", "defect", "pattern", "fail", "failed", "bad", "new pattern")}
SKIP = {_squash(w) for w in ("skip", "unsure", "unknown", "n/a", "not reviewed", "looked at")}
TYPES = {_squash(t): t for t in trends.TYPES}; TYPES.update(doughnut="Donut", edgelocal="Edge-Loc", local="Loc", nearfull="Near-full")
CALL_COLUMNS = ("engineer_call", "engineer", "decision", "disposition", "call", "pattern", "label")


def parse_codes(items):
    """--code OK2=pass --code ER=Edge-Ring  ->  {"ok2": "pass", "er": "Edge-Ring"}"""
    out = {}
    for it in items or []:
        k, eq, v = it.rpartition("="); m = _meaning(v, {}) if eq else None
        if not k.strip() or not v.strip() or m is None:
            raise ValueError("--code %s: write YOURCODE=pass, YOURCODE=flag, YOURCODE=skip or YOURCODE=<one of %s>" % (it, ", ".join(trends.TYPES)))
        out[k.strip().lower()] = v.strip()
    return out


def _meaning(text, codes):
    """One engineer's cell -> ("pass" | "flag" | "skip", set of pattern names), or None when the words are not known."""
    t = text.strip()
    if t.lower() in codes: return _meaning(codes[t.lower()], {})
    if _squash(t) in TYPES: return "flag", {TYPES[_squash(t)]}
    for words, m in ((PASS, "pass"), (FLAG, "flag"), (SKIP, "skip")):
        if _squash(t) in words: return m, set()
    parts = [p for p in re.split(r"[+/;,|&]", t) if p.strip()]
    if len(parts) < 2: return None
    got = [_meaning(p, codes) for p in parts]
    return None if None in got else _merge(got)


def _merge(ms):
    """Several entries for one wafer: flagged if any of them flags it."""
    kinds = {k for k, _ in ms}
    return ("flag" if "flag" in kinds else "pass" if "pass" in kinds else "skip"), set().union(*(t for _, t in ms))


def read_calls(path, codes):
    """Engineers' file -> [(lot, wafer, meaning, text as written)]. Rows left blank are dropped."""
    cols, rows = read_rows(open(path, "rb").read())
    col = next((c for c in CALL_COLUMNS if c in cols), None)
    if "wafer" not in cols or col is None:
        raise ValueError("%s needs the columns lot, wafer and engineer_call; it has: %s" % (os.path.basename(path), ", ".join(cols) or "nothing"))
    out, unknown = [], collections.Counter()
    for _, r in rows:
        text = r.get(col, "")
        if not text: continue
        m = _meaning(text, codes)
        if m is None: unknown[text] += 1
        else: out.append((r.get("lot", ""), r.get("wafer", ""), m, text))
    if unknown:
        raise ValueError("these entries in %s are not words the tool knows: %s\nSay what each one means and run again, for example: --code \"%s=flag\"\n"
                         "The meaning can be pass, flag, skip (not a decision) or a pattern: %s."
                         % (os.path.basename(path), ", ".join("%s (%d)" % u for u in unknown.most_common(20)), unknown.most_common(1)[0][0], ", ".join(trends.TYPES)))
    return out


def _loose(name, lot=""):
    """Wafer 3 is written 3, 03, W03 or LOT7-03 depending on the system; compare them without the decoration."""
    n = name.strip().lower(); l = lot.strip().lower()
    if l and n.startswith(l) and n != l: n = n[len(l):].lstrip(" _-.#")
    m = re.fullmatch(r"(?:wafer|wf|w|#)?[ _\-#]*0*(\d+)", n)
    return m.group(1) if m else n


def attach_calls(rows, calls):
    """Put each engineer decision on its wafer (exact names first, then loosely). Returns how many found no wafer."""
    exact = {(r["lot"], r["wafer"]): r for r in rows}; loose = collections.defaultdict(list); by_wafer = collections.defaultdict(list)
    for r in rows:
        loose[(_loose(r["lot"]), _loose(r["wafer"], r["lot"]))].append(r); by_wafer[r["wafer"].strip().lower()].append(r)
    found, lost = {}, 0
    for lot, wafer, m, text in calls:
        r = exact.get((lot, wafer))
        if r is None:
            c = loose[(_loose(lot), _loose(wafer, lot))] or ([] if lot else by_wafer[wafer.strip().lower()])
            r = c[0] if len(c) == 1 else None      # two candidates: do not guess
        if r is None: lost += 1
        else: found.setdefault(id(r), (r, []))[1].append((m, text))
    for r, got in found.values(): r["engineer"] = _merge([m for m, _ in got]); r["engineer_text"] = " | ".join(t for _, t in got)
    return lost


# ---------------------------------------------------------------- scoring
class _Level:
    """Stands in for the product config, with one sensitivity level for every product."""
    def __init__(self, threshold): self.threshold = threshold
    def checker_threshold(self, product): return self.threshold


def status(predicted):
    if predicted == "Unknown product": return "not judged"
    return "not flagged" if predicted in ("none", "clean") else "flagged"


def flagged_by_level(tri, wafers, pc):
    """For each wafer, the sensitivity levels that flag it. A level with a higher threshold can only flag wafers the level
    before it flagged, so each level is scored on those alone (tests/test_pilot_report.py checks this against scoring all)."""
    order = sorted(((tri.checker_threshold if l == "default" else pc.levels[l]), l) for l in LEVELS)
    out = [set() for _ in wafers]; left = list(range(len(wafers))); type_model, tri.ml = tri.ml, None   # only flagged or not matters here
    try:
        for thr, level in order:
            if not left: break
            got = ts._triage_by_product(tri, [wafers[i] for i in left], _Level(thr))
            left = [i for i, r in zip(left, got) if status(r["predicted"]) == "flagged"]
            for i in left: out[i].add(level)
    finally: tri.ml = type_model
    return out


def _read(path, good_bins):
    if open(path, "rb").read(2) != b"\x1f\x8b": return read_any(path, good_bins)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, os.path.basename(path)[:-3] if path.lower().endswith(".gz") else os.path.basename(path))
        with gzip.open(path, "rb") as a, open(p, "wb") as b: shutil.copyfileobj(a, b)
        return read_any(p, good_bins)


def find_files(folder, skip):
    skip = {os.path.realpath(p) for p in skip}; out = []
    for d, dirs, files in os.walk(folder):
        dirs[:] = sorted(x for x in dirs if not x.startswith(".") and x != OUT_NAME and os.path.realpath(os.path.join(d, x)) not in skip)
        out += [os.path.join(d, f) for f in sorted(files) if not f.startswith((".", "~$")) and os.path.realpath(os.path.join(d, f)) not in skip]
    return out


def score_folder(files, folder, s, say=print):
    """Score file by file (maps are dropped as soon as they are scored). Returns (rows, skipped files, repeats dropped)."""
    tri, pc = ts.triage_model(s), ts.product_config(s); rows, skipped, repeats, last = {}, [], 0, time.time()
    for n, path in enumerate(files, 1):
        name = os.path.relpath(path, folder)
        try:
            with warnings.catch_warnings(record=True) as said:
                warnings.simplefilter("always"); wafers = _read(path, s["good_bins"])
            if not wafers: raise ValueError("no wafer maps found in it")
        except Exception as e:                       # one odd file must not stop a run over months of lots
            skipped.append((name, "not read", str(e) or type(e).__name__)); continue
        skipped += [(name, "partly read", str(w.message)) for w in said if w.category is UserWarning]
        res = ts.score_wafers(wafers, s, store=False)
        for i, (r, lv) in enumerate(zip(res, flagged_by_level(tri, wafers, pc))):
            r = {k: r.get(k) for k in ("lot", "wafer", "product", "tester", "start_time", "predicted", "defect_types", "reason", "p_any_defect", "sensitivity")}
            for k in ("lot", "wafer", "product", "tester"): r[k] = str(r[k] or "")
            r.update(file=name, levels=lv, status=status(r["predicted"]))
            key = (r["lot"], r["wafer"]) if r["wafer"] else (name, i)
            if key in rows:                          # tested again, or the same file twice: the later test counts
                repeats += 1
                if (r["start_time"] or "") < (rows[key]["start_time"] or ""): continue
            rows[key] = r
        if time.time() - last > 5: last = time.time(); say("  %d of %d files, %d wafers" % (n, len(files), len(rows)))
    return list(rows.values()), skipped, repeats


# ---------------------------------------------------------------- codes instead of names
def _letters(i):
    s = ""
    while True:
        s = chr(65 + i % 26) + s; i = i // 26 - 1
        if i < 0: return s


def make_codes(rows):
    """Real name -> code. Products are lettered by wafer count, lots and testers numbered in the order they come."""
    count = collections.Counter(r["product"] for r in rows)
    prods = sorted(count, key=lambda p: -count[p]); lots = list(dict.fromkeys(r["lot"] for r in rows)); testers = list(dict.fromkeys(r["tester"] for r in rows))
    named = [p for p in prods if p]
    return {"product": dict({p: "PROD-" + _letters(i) for i, p in enumerate(named)}, **{"": "no product given"}),
            "lot": dict({l: "LOT%03d" % (i + 1) for i, l in enumerate(x for x in lots if x)}, **{"": "no lot given"}),
            "tester": dict({t: "TESTER-%d" % (i + 1) for i, t in enumerate(x for x in testers if x)}, **{"": "no tester given"})}


# ---------------------------------------------------------------- counting
def compare(rows, flagged=lambda r: r["status"] == "flagged"):
    """Tool against engineers. Wafers the tool did not judge (unknown grid size) are counted apart, not as misses."""
    c = collections.Counter()
    for r in rows:
        kind = r.get("engineer", ("skip", None))[0]
        if kind == "skip": continue
        c[kind] += 1; c[kind + "/" + ("not judged" if r["status"] == "not judged" else "flagged" if flagged(r) else "not flagged")] += 1
    return {"engineers_flagged": c["flag"], "both_flagged": c["flag/flagged"], "missed": c["flag/not flagged"], "flagged_not_judged": c["flag/not judged"],
            "engineers_passed": c["pass"], "false_alarms": c["pass/flagged"], "both_passed": c["pass/not flagged"], "passed_not_judged": c["pass/not judged"]}


def naming(rows):
    """Wafers both flagged and the engineer named the pattern: did the tool name the same one?"""
    out = {t: collections.Counter() for t in trends.TYPES}
    for r in rows:
        kind, types = r.get("engineer", ("skip", set()))
        if kind != "flag" or not types or r["status"] != "flagged": continue
        tool = trends._types(r) if r["predicted"] != "Row-stripe" else set()
        for t in types: out[t]["same" if tool == types else "partly" if tool & types else "different"] += 1
    return {t: c for t, c in out.items() if c}


def replay_alerts(rows, pc):
    """Run the trend rule lot by lot, as it would have run live. [(group, name, defect type, lot)], one per alert."""
    G = trends.groups(rows); n_tests = len(G) * len(trends.TYPES); out = []
    for (kind, name), rs in G.items():
        cfg = pc.alert_cfg(name, trends.CFG) if kind == "product" else trends.CFG
        out += [(kind, name, a["defect_type"], a["lots"][-1]) for a in trends.scan(rs, cfg, n_tests)]
    return out


def disagreements(rows):
    out = []
    for r in rows:
        kind = r.get("engineer", ("skip", None))[0]
        if (kind, r["status"]) in (("flag", "not flagged"), ("pass", "flagged")): out.append(r)
    return sorted(out, key=lambda r: r["engineer"][0] != "flag")       # misses first: they matter most


def _tool_words(r):
    if r["status"] == "not flagged": return "no pattern"
    return "Row stripes" if r["predicted"] == "Row-stripe" else (r["defect_types"] if trends._types(r) else r["predicted"])


def _engineer_words(r):
    kind, types = r["engineer"]; return "passed" if kind == "pass" else " + ".join(sorted(types)) or "flagged, no pattern named"


def interval(k, n):
    """95% Wilson interval of a share."""
    z, p = 1.96, k / n; d = 1 + z * z / n; mid = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - h), min(1.0, mid + h)


def build(rows, n_files, skipped, repeats, unmatched, pc, version):
    """Everything the report says, with codes in place of names. Both files in send/ are written from this alone."""
    codes = make_codes(rows); prods = sorted({r["product"] for r in rows}, key=lambda p: (p == "", len(codes["product"][p]), codes["product"][p]))
    groups = [("All", rows)] + ([(codes["product"][p], [r for r in rows if r["product"] == p]) for p in prods] if prods != [""] else [])
    def used(rs):
        s = {r["sensitivity"] if r["sensitivity"] in LEVELS else "custom" for r in rs}; return s.pop() if len(s) == 1 else "mixed"
    def counts(rs):
        st = collections.Counter(r["status"] for r in rs)
        return {"lots": len({r["lot"] for r in rs}), "wafers": len(rs), "flagged": st["flagged"], "not_flagged": st["not flagged"], "not_judged": st["not judged"],
                "unlike_training_maps": sum((r["reason"] or "").startswith("unverified") for r in rs)}
    alerts = collections.Counter((k, "all wafers" if k == "all" else codes[k][n], t) for k, n, t, _ in replay_alerts(rows, pc))
    return {"version": version, "files": n_files - sum(k == "not read" for _, k, _ in skipped), "files_not_read": sum(k == "not read" for _, k, _ in skipped),
            "repeats": repeats, "testers": len({r["tester"] for r in rows if r["tester"]}), "no_time": sum(not r["start_time"] for r in rows),
            "engineer_rows_without_wafer": unmatched, "groups": [g for g, _ in groups], "sensitivity": {g: used(rs) for g, rs in groups},
            "counts": {g: counts(rs) for g, rs in groups}, "types": collections.Counter(t for r in rows if r["status"] == "flagged" for t in (["Row stripes"] if r["predicted"] == "Row-stripe" else sorted(trends._types(r)))),
            "compare": {g: compare(rs) for g, rs in groups},
            "levels": {g: {l: dict(compare(rs, lambda r: l in r["levels"]), flagged=sum(l in r["levels"] for r in rs)) for l in LEVELS} for g, rs in groups},
            "naming": naming(rows), "alerts": alerts,
            "cases": [(codes["product"][r["product"]], codes["lot"][r["lot"]], _engineer_words(r), _tool_words(r), r["p_any_defect"], (r["reason"] or "").startswith("unverified")) for r in disagreements(rows)]}, codes


# ---------------------------------------------------------------- writing
CSS = """body{font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:#1c2733;max-width:60rem;margin:2rem auto;padding:0 1rem}
h1{font-size:1.6rem;margin:0 0 .3rem}h2{font-size:1.15rem;margin:2rem 0 .4rem}p{margin:.4rem 0;max-width:46rem}.q{color:#56636f}
.t{overflow-x:auto}table{border-collapse:collapse;margin:.6rem 0;font-size:.92rem}th,td{padding:.3rem .8rem .3rem 0;text-align:left;border-bottom:1px solid #d9dfe5;vertical-align:bottom}
th{font-weight:600}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}.box{border:1px solid #d9dfe5;border-radius:6px;padding:.6rem 1rem;margin:1rem 0}
@media print{body{margin:0;font-size:11px}h2{break-after:avoid}tr{break-inside:avoid}}"""


def _pct(k, n): return "%.1f%%" % (100 * k / n) if n else "-"


def _table(head, body):
    """Columns whose cells are all numbers, shares or dashes are right-aligned."""
    num = [all(re.fullmatch(r"-|[\d,.]+%?", str(r[j])) for r in body) for j in range(len(head))]
    def row(tag, cells): return "<tr>" + "".join("<%s%s>%s</%s>" % (tag, " class=n" if n else "", html.escape(str(c)), tag) for c, n in zip(cells, num)) + "</tr>"
    return "<div class=t><table>" + row("th", head) + "".join(row("td", r) for r in body) + "</table></div>"


def _share(k, n, words):
    lo, hi = interval(k, n); return "<b>%d of %d (%s)</b> %s. With this many wafers the true share is likely between %.0f%% and %.0f%%." % (k, n, _pct(k, n), words, 100 * lo, 100 * hi)


def to_html(d, counts_only=False):
    a = d["counts"]["All"]; c = d["compare"]["All"]; have = c["engineers_flagged"] + c["engineers_passed"]; H = []; p = H.append
    p("<h1>Wafer triage pilot report</h1><p class=q>Tool version %s. Made on the fab's own computer by <code>pilot_report.py</code>.</p>" % html.escape(d["version"]))
    p("<div class=box><p><b>In this file:</b> counts of wafers%s.</p><p><b>Not in this file:</b> wafer maps, die counts, yield, bins, dates, "
      "and the real names of lots, wafers, products, testers and files. Codes such as PROD-A and LOT001 were made up for this report; the list that links them to real names stayed in the "
      "<code>keep_private</code> folder.</p></div>" % ("" if counts_only or not have else " and a list of cases where an engineer and the tool disagreed"))
    p("<h2>What was scored</h2><p>%d wafers from %d lots, read from %d files.%s%s</p>" % (a["wafers"], a["lots"], d["files"],
      " %d files could not be read and are not counted." % d["files_not_read"] if d["files_not_read"] else "",
      " %d repeated wafers (retests or copies) were counted once, using the later test." % d["repeats"] if d["repeats"] else ""))
    p(_table(["Product", "Setting", "Lots", "Wafers", "Flagged", "Share flagged", "Not flagged", "Not judged", "Unlike training maps"],
             [[g, d["sensitivity"][g], x["lots"], x["wafers"], x["flagged"], _pct(x["flagged"], x["wafers"]), x["not_flagged"], x["not_judged"], x["unlike_training_maps"]] for g, x in d["counts"].items()]))
    p("<p class=q>Not judged: the tool has never seen a labelled wafer with this die grid, so it does not guess. Unlike training maps: the tool made a call, but the wafer looks unlike "
      "anything it learned from. These wafers are also counted as flagged, not flagged or not judged.</p>")
    if d["types"]: p("<p>Patterns named on flagged wafers (a wafer can have more than one):</p>" + _table(["Pattern", "Wafers"], d["types"].most_common()))
    p("<h2>Compared with the engineers</h2>")
    if not have:
        p("<p>No engineer decisions were given, so this report cannot say whether the calls were right.</p>")
    else:
        judged_f, judged_p = c["both_flagged"] + c["missed"], c["false_alarms"] + c["both_passed"]
        p("<p>%d wafers had an engineer's decision%s.</p>" % (have, "; %d more decisions named a wafer that was not in the files" % d["engineer_rows_without_wafer"] if d["engineer_rows_without_wafer"] else ""))
        if judged_f: p("<p>Of the wafers engineers flagged, the tool also flagged %s The pilot's goal is %.0f%% or more.</p>" % (_share(c["both_flagged"], judged_f, "it could judge"), 100 * TARGET_CAUGHT))
        if judged_p: p("<p>Of the wafers engineers passed, the tool flagged %s The pilot's goal is under %.0f%%.</p>" % (_share(c["false_alarms"], judged_p, "it could judge"), 100 * TARGET_FALSE))
        p(_table(["Product", "Engineers flagged", "Tool flagged too", "Tool missed", "Not judged", "Engineers passed", "Tool flagged anyway", "Tool passed too", "Not judged"],
                 [[g] + [x[k] for k in ("engineers_flagged", "both_flagged", "missed", "flagged_not_judged", "engineers_passed", "false_alarms", "both_passed", "passed_not_judged")] for g, x in d["compare"].items()]))
        if d["naming"]:
            p("<p>Pattern names, on wafers both flagged where the engineer named a pattern:</p>" +
              _table(["Engineer's pattern", "Same name", "Partly the same", "Different"], [[t, x["same"], x["partly"], x["different"]] for t, x in d["naming"].items()]))
    p("<h2>What each sensitivity setting would have done</h2><p>The same wafers at the tool's four settings. Strict misses the least and flags the most.</p>")
    p(_table(["Product", "Setting", "Flagged"] + (["Missed", "Flagged but passed by engineers"] if have else []),
             [[g, l, x["flagged"]] + ([x["missed"], x["false_alarms"]] if have else []) for g, by in d["levels"].items() for l, x in by.items()]))
    p("<h2>Trend alerts</h2><p>Each lot was compared with the 20 lots before it, as the tool would have done live. An alert that stays on for several lots counts once per lot.%s</p>"
      % (" %d wafers had no test time, so lots were taken in file order where times were missing." % d["no_time"] if d["no_time"] else ""))
    p(_table(["Where", "Pattern", "Alerts"], [[g, t, n] for (_, g, t), n in sorted(d["alerts"].items())]) if d["alerts"] else "<p>No alerts.%s</p>" % (" The rule needs at least 6 lots." if a["lots"] < 6 else ""))
    if have and not counts_only:
        p("<h2>Cases where they disagreed</h2>")
        if not d["cases"]: p("<p>None.</p>")
        else:
            p("<p>%d cases, misses first%s. The score is the pattern model's probability of any defect, from 0 to 1; a second check makes the final call, so a flagged wafer can have a low score.</p>" % (len(d["cases"]), "; the first %d are listed" % MAX_CASES if len(d["cases"]) > MAX_CASES else ""))
            p(_table(["Case", "Product", "Lot", "Engineer", "Tool", "Score", "Unlike training maps"],
                     [[i, g, l, e, t, "%.2f" % s, "yes" if nov else ""] for i, (g, l, e, t, s, nov) in enumerate(d["cases"][:MAX_CASES], 1)]))
    return "<!DOCTYPE html>\n<html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width'><title>Wafer triage pilot report</title><style>%s</style></head><body>\n%s\n</body></html>\n" % (CSS, "\n".join(H))


def to_table(d):
    """The counts as (section, product, setting, measure, count) rows."""
    out = [("run", "All", "", k, d[k]) for k in ("files", "files_not_read", "repeats", "testers", "no_time", "engineer_rows_without_wafer")]
    for g in d["groups"]:
        s = d["sensitivity"][g]
        out += [("wafers", g, s, k, v) for k, v in d["counts"][g].items()] + [("engineers", g, s, k, v) for k, v in d["compare"][g].items()]
        out += [("by_setting", g, l, k, v) for l, x in d["levels"][g].items() for k, v in x.items()]
    out += [("patterns", "All", d["sensitivity"]["All"], t, n) for t, n in d["types"].most_common()]
    out += [("pattern_names", "All", d["sensitivity"]["All"], "%s: %s" % (t, k), x[k]) for t, x in d["naming"].items() for k in ("same", "partly", "different")]
    return out + [("alerts", g, "", t, n) for (_, g, t), n in sorted(d["alerts"].items())]


def _csv(path, head, rows):
    # utf-8-sig so that Excel shows names with accents correctly
    with open(path, "w", newline="", encoding="utf-8-sig") as f: w = csv.writer(f); w.writerow(head); w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Score a folder of wafer files on this computer and write a report of counts, with no wafer maps or real names in it.")
    ap.add_argument("folder", help="folder with STDF, E142, CSV or .npz files (subfolders are read too)")
    ap.add_argument("--engineer", metavar="CSV", help="what your engineers decided: columns lot, wafer, engineer_call (default: engineer_calls.csv in the output folder, once filled in)")
    ap.add_argument("--code", action="append", metavar="YOURS=MEANING", help="what one of your own codes means: pass, flag, skip or a pattern name; can be repeated")
    ap.add_argument("--out", help="output folder (default: FOLDER/%s)" % OUT_NAME)
    ap.add_argument("--counts-only", action="store_true", help="leave the list of disagreement cases out of the report")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.folder): sys.exit("%s is not a folder" % a.folder)
    out = a.out or os.path.join(a.folder, OUT_NAME); calls_path = a.engineer or os.path.join(out, CALLS_NAME)
    if a.engineer and not os.path.isfile(a.engineer): sys.exit("%s not found" % a.engineer)
    if os.path.realpath(out) == os.path.realpath(a.folder): sys.exit("--out must not be the folder with the wafer files")
    send, keep = os.path.join(out, "send"), os.path.join(out, "keep_private")
    try:                                             # find problems before the scoring, which can take minutes
        calls = read_calls(calls_path, parse_codes(a.code)) if os.path.isfile(calls_path) else []
        for d in (send, keep): os.makedirs(d, exist_ok=True)
    except (ValueError, OSError) as e: sys.exit(str(e))
    s = dict(ts.settings(), no_review=True, db=None)
    files = find_files(a.folder, [out, calls_path]); print("Scoring %d files on this computer..." % len(files))
    rows, skipped, repeats = score_folder(files, a.folder, s)
    _csv(os.path.join(keep, "skipped_files.csv"), ["file", "what", "why"], skipped)
    if not rows: sys.exit("No wafer maps could be read from %s. Reasons per file: %s" % (a.folder, os.path.join(keep, "skipped_files.csv")))
    unmatched = attach_calls(rows, calls)
    if calls and unmatched == len(calls):
        sys.exit("None of the %d engineer decisions match a wafer. The decisions name lot %r, wafer %r; the files have lot %r, wafer %r." % (len(calls), calls[0][0], calls[0][1], rows[0]["lot"], rows[0]["wafer"]))
    pc = ts.product_config(s); d, codes = build(rows, len(files), skipped, repeats, unmatched, pc, ts.model_version(s))

    with open(os.path.join(send, "pilot_report.html"), "w", encoding="utf-8") as f: f.write(to_html(d, a.counts_only))
    _csv(os.path.join(send, "pilot_report.csv"), ["section", "product", "setting", "measure", "count"], to_table(d))
    _csv(os.path.join(keep, "names.csv"), ["kind", "code", "real name"], [(k, c, n) for k, m in codes.items() for n, c in m.items() if n])
    _csv(os.path.join(keep, "disagreements.csv"), ["case", "lot", "wafer", "product", "file", "engineer", "tool", "score", "reason"],
         [(i, r["lot"], r["wafer"], r["product"], r["file"], r["engineer_text"], _tool_words(r), "%.3f" % r["p_any_defect"], r["reason"]) for i, r in enumerate(disagreements(rows), 1)])
    _csv(os.path.join(keep, "all_wafers.csv"), ["lot", "wafer", "product", "tester", "time", "file", "result", "tool", "reason", "engineer"],
         [(r["lot"], r["wafer"], r["product"], r["tester"], r["start_time"], r["file"], r["status"], _tool_words(r) if r["status"] != "not judged" else "", r["reason"], r.get("engineer_text", "")) for r in rows])
    if not calls and not a.engineer:                 # never overwrite a file somebody has typed into
        _csv(calls_path, ["lot", "wafer", "engineer_call"], [(r["lot"], r["wafer"], "") for r in rows])

    x, c = d["counts"]["All"], d["compare"]["All"]
    print("%d wafers from %d lots: %d flagged, %d not flagged, %d not judged (unknown die grid)." % (x["wafers"], x["lots"], x["flagged"], x["not_flagged"], x["not_judged"]))
    if d["files_not_read"]: print("%d files could not be read; see %s" % (d["files_not_read"], os.path.join(keep, "skipped_files.csv")))
    if calls:
        print("Engineers flagged %d: the tool flagged %d of them, missed %d, did not judge %d." % (c["engineers_flagged"], c["both_flagged"], c["missed"], c["flagged_not_judged"]))
        print("Engineers passed %d: the tool flagged %d of them anyway." % (c["engineers_passed"], c["false_alarms"]))
        if unmatched: print("%d engineer decisions named a wafer that is not in the files." % unmatched)
    elif not a.engineer:
        print("To compare with your engineers, fill in the engineer_call column of %s\n  (pass, flag, or a pattern name; leave blank if nobody looked) and run the same command again." % calls_path)
    print("Report: %s\nNothing has been sent. Read the report first; the keep_private folder has your real names and should stay with you." % os.path.join(send, "pilot_report.html"))


if __name__ == "__main__":
    main()
