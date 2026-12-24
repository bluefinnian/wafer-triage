"""Reviewer workspace: go through flagged wafers one at a time, see why each was flagged and the most similar
confirmed wafers, accept or correct the call with the keyboard, look at whole lots, and keep every correction
(reviews/corrections.csv plus the map itself) as labelled data for retraining.
Input: tester files (STDF, SEMI E142 XML, CSV), or .npz with one 2-D map per array (values 0/1/2, arrays named
LOT__WAFER). Files with bin codes also get a bin view: which bins the flagged pattern is made of."""
import os, sys, csv, hashlib, datetime
import numpy as np
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "app")]
import ui
try:
    import torch  # noqa: F401  (full install)
    from wt_infer import Triage
    from wt_data import CLASSES
    from wt_shape import features, explain
except ImportError:  # in-browser demo: NumPy twins, checked by src/check_numpy_twin.py
    from wt_infer_np import Triage, CLASSES
    from wt_shape_np import features, explain
IN_BROWSER = sys.platform == "emscripten"
from fab_io import read_upload
from product_config import ProductConfig, apply_good_bins
from bin_pattern import pattern_bins, pattern_mask

TYPES = CLASSES[1:]; CHOICES = TYPES + ["none", "New pattern"]
REV = os.path.join(ROOT, "reviews"); LOG = os.path.join(REV, "corrections.csv")
FIELDS = ["time_utc", "reviewer", "batch", "wafer", "lot", "map_sha1", "model_call", "model_types", "reviewer_types", "agreed", "note"]
BIN_COL = np.array([ui.FAIL, [230, 126, 34], [142, 68, 173], [22, 160, 133], [241, 196, 15], [91, 107, 118]], np.uint8)  # top bins, then "other"


@st.cache_resource
def load():
    return Triage(os.path.join(ROOT, "models", "final"), no_review=True)


def bin_colours(m, b):
    """Failing dies coloured by bin (the pattern's bins first, up to 5 bins, then dark grey for the rest); passing dies pale."""
    m = np.asarray(m); f = m == 2; pm = pattern_mask(m) & f; top = []
    for sel in (pm, f):   # the pattern's own bins first, so its main bin gets the strongest colour
        u, c = np.unique(b[sel], return_counts=True); top += [int(x) for x in u[np.argsort(-c, kind="stable")] if int(x) not in top]
    top = top[:5]
    img = np.zeros(m.shape + (3,), np.uint8); img[m == 1] = ui.PASS
    for i, v in enumerate(top): img[f & (b == v)] = BIN_COL[i]
    img[f & ~np.isin(b, top)] = BIN_COL[5]
    return img, top


def hexc(c): return "#%02x%02x%02x" % tuple(int(v) for v in c)


def load_batch(files, pc, name):
    """Tester files -> the batch in ss: names, maps, bins (None when a file has pass/fail only) and products."""
    names, maps, bins, prods, problems = [], [], [], [], []
    for fn, data in files:
        try: got, said = read_upload(fn, data)
        except Exception as e: problems.append("%s: %s" % (fn, e)); continue   # one unreadable file should not stop the rest
        problems += ["%s, in part: %s" % (fn, s) for s in said]
        for w in got:
            apply_good_bins(w, pc.good_bins(w.meta.get("product")))
            names.append("%s__%s" % (w.meta.get("lot") or os.path.splitext(fn)[0], w.meta.get("wafer") or len(names) + 1))
            maps.append(w.map); prods.append(w.meta.get("product", ""))
            bins.append(None if w.meta.get("bin_kind") == "pass_fail" else w.bins)
    ss.update(pc=pc, names=ui.unique(names), maps=maps, bins=bins, prods=prods, problems=problems, batch_name=name[:120],
              batch_id=ui.fingerprint(files), pos=0)
    ss.pop("rows", None)


def forget_batch():
    for k in ("maps", "rows", "batch_id"): ss.pop(k, None)


def lot_of(name): return name.split("__")[0] if "__" in name else "(no lot)"


def button(label, key, shortcut, **kw):
    try: return st.button(label, key=key, shortcut=shortcut, **kw)
    except TypeError: return st.button(label, key=key, **kw)   # older Streamlit: no keyboard shortcuts


def log_review(r, reviewer_types, note):
    os.makedirs(os.path.join(REV, "maps"), exist_ok=True)
    m = np.ascontiguousarray(ss.maps[r["index"]]).astype(np.uint8); h = hashlib.sha1(m.tobytes() + str(m.shape).encode()).hexdigest()
    np.save(os.path.join(REV, "maps", h + ".npy"), m)
    model_types = r.get("defect_types", r["predicted"])
    rec = {"time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "reviewer": ss.get("reviewer", "") or "anonymous",
           "batch": ss.batch_name, "wafer": r["name"], "lot": lot_of(r["name"]), "map_sha1": h, "model_call": r["predicted"],
           "model_types": model_types, "reviewer_types": " + ".join(reviewer_types),
           "agreed": sorted(model_types.split(" + ")) == sorted(reviewer_types), "note": note}
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new: w.writeheader()
        w.writerow(rec)
    done[r["name"]] = rec["reviewer_types"]


tri = load(); ss = st.session_state
ss.setdefault("done", {}); ss.setdefault("pos", 0)
ui.page("Reviewer workspace", "Go through the flagged wafers one at a time: see why each was flagged, compare it with confirmed wafers, "
        "then accept the call or correct it.")
with st.sidebar:
    ss.reviewer = st.text_input("Your name (saved with each review)", ss.get("reviewer", ""))
    scope = st.radio("Queue", ["Flagged wafers only", "All wafers"], help="Flagged: called defective, unverified, unknown product or row stripes.")
    st.caption("Keys: A accept, S save correction, J next, K back.")

PC_PATH = os.environ.get("WT_PRODUCT_CONFIG"); DEMO_PC = os.path.join(ROOT, "app", "demo_product_config.json")
ups = st.file_uploader("Wafer files: STDF, SEMI E142 XML, CSV, or .npz maps (name arrays LOT__WAFER for the lot view)",
                       type=["stdf", "std", "xml", "csv", "npz"], accept_multiple_files=True, key="rev_files",
                       on_change=lambda: ss.rev_files or forget_batch())   # all files removed: back to the start
if ups:
    files = [(u.name, u.getvalue()) for u in ups]
    if ss.get("batch_id") != ui.fingerprint(files):
        load_batch(files, ProductConfig(PC_PATH or "", os.path.join(ROOT, "models", "final")), ", ".join(n for n, _ in files))
if "maps" not in ss:
    d1, d2 = st.columns(2)
    if d1.button("Load the demo batch (3 WM-811K test lots)", type="primary", width="stretch"):
        load_batch([("demo_review.npz", open(os.path.join(ROOT, "app", "demo_review.npz"), "rb").read())], ProductConfig("", None), "demo_review.npz"); st.rerun()
    if d2.button("Load the demo lots with bin codes (STDF, bins simulated)", width="stretch"):
        dd = os.path.join(ROOT, "app", "demo_bins")
        load_batch([(f, open(os.path.join(dd, f), "rb").read()) for f in sorted(os.listdir(dd))],
                   ProductConfig(DEMO_PC, os.path.join(ROOT, "models", "final")), "demo_bins (STDF)"); st.rerun()
    st.caption("Upload files or load a demo batch."); st.stop()
if not ups: st.sidebar.button("Choose another batch", on_click=forget_batch, icon=":material/arrow_back:")
for p in ss.problems: st.error("Could not read " + p)
if not ss.maps: st.stop()

if "rows" not in ss:
    rows = ui.score(tri, ss.maps, True)
    for r in rows: r["name"] = ss.names[r["index"]]
    ss.rows = sorted(rows, key=lambda r: r["index"])
done = ss.done.setdefault(ss.batch_id, {})   # reviewed wafers of this batch: another batch can use the same wafer names

def flagged(r): return r["predicted"] != "clean" and (r["predicted"] != "none" or r["reason"] != "model")   # clean: no failing die at all
queue = [r for r in ss.rows if scope == "All wafers" or flagged(r)]
if ss.get("scope") != scope:   # stay on the same wafer when the queue changes
    here = next((i for i, r in enumerate(queue) if r["name"] == ss.get("here")), 0); ss.pos = here; ss.scope = scope
todo = [r for r in queue if r["name"] not in done]
ui.tiles(("Wafers in batch", len(ss.rows)), ("In queue", len(queue)), ("Reviewed", len([r for r in queue if r["name"] in done])), ("Left", len(todo)))

if IN_BROWSER:
    st.caption("This demo runs in your browser: saved reviews last only while this tab is open. Use **Download corrections (CSV)** "
               "on the Corrections log tab to keep them.")
tab_q, tab_lot, tab_log = st.tabs(["Review queue", "Lot view", "Corrections log"])
def review_queue():
    if not queue: st.success("Nothing flagged in this batch."); return
    if not todo: st.success("Every wafer in this queue is reviewed. The Corrections log tab has the results.")
    ss.pos = min(ss.pos, len(queue) - 1); r = queue[ss.pos]; ss.here = r["name"]; m = ss.maps[r["index"]]
    wk = "%s_%d" % (ss.batch_id, r["index"])
    left, mid, right = st.columns([1.3, 1.3, 1.1], gap="large")
    with left:
        st.subheader(r["name"].replace("__", " / "), anchor=False)
        st.caption("Wafer %d of %d in the queue" % (ss.pos + 1, len(queue)))
        b = ss.bins[r["index"]] if ss.get("bins") else None
        view = st.radio("Colour", ["Pass / fail", "Bins"], horizontal=True, key="view", label_visibility="collapsed") if b is not None else "Pass / fail"
        if view == "Bins":
            img, top = bin_colours(m, b); ui.show_wafer(m, colours=img)
            prod = ss.prods[r["index"]]
            ui.key(*[(hexc(BIN_COL[i]), ("bin %d %s" % (v, ss.pc.bin_name(prod, v))).strip()) for i, v in enumerate(top)], (hexc(BIN_COL[5]), "other bins"), (ui.PASS_HEX, "passing"))
        else:
            ui.show_wafer(m); ui.pass_fail_key(); st.caption("%dx%d dies" % m.shape)
    with mid:
        call = r.get("defect_types", r["predicted"])
        st.caption("Model call"); st.subheader(call, anchor=False)
        if r["reason"] != "model": st.warning(r["reason"])
        st.markdown("**Why:**\n" + "\n".join("- " + s for s in explain(features(m))))
        if b is not None and (m == 2).any():
            prod = ss.prods[r["index"]]; pb = pattern_bins(m, b, lambda v: ss.pc.bin_name(prod, v))
            st.markdown("**Bins:** " + pb["sentence"])
            st.dataframe([{"Bin": ("%d %s" % (x["bin"], x["name"])).strip(), "In pattern": "%d (%.0f%%)" % (x["in_pattern"], 100 * x["share_of_pattern"]),
                           "Scattered": "-" if x["share_of_scattered"] is None else "%d (%.0f%%)" % (x["scattered"], 100 * x["share_of_scattered"])}
                          for x in pb["rows"]], hide_index=True, width="stretch")
        Q, _ = tri.defect_types([m])
        if Q is not None:
            st.markdown("**Type scores** (multi-label model)")
            for j in np.argsort(-Q[0])[:4]: st.progress(float(Q[0, j]), text="%s %.0f%%" % (TYPES[j], 100 * Q[0, j]))
        if r["name"] in done: st.info("Already reviewed: %s" % done[r["name"]])
        default = [t for t in call.split(" + ") if t in CHOICES] or ["none"]
        try: pick = st.pills("Correct types", CHOICES, selection_mode="multi", default=default, key="pick_" + wk, wrap=True)
        except TypeError: pick = st.pills("Correct types", CHOICES, selection_mode="multi", default=default, key="pick_" + wk)
        note = st.text_input("Note (optional)", key="note_" + wk)
        b1, b2 = st.columns(2)
        with b1: acc = button("Accept", "acc", "a", type="primary", width="stretch")
        with b2: save = button("Save correction", "save", "s", width="stretch")
        b3, b4 = st.columns(2)
        with b3: back = button("Back", "back", "k", width="stretch")
        with b4: nxt = button("Next", "next", "j", width="stretch")
        if acc: log_review(r, default, note); ss.pos = min(ss.pos + 1, len(queue) - 1); st.rerun()
        if save:
            if not pick: st.error("Pick at least one type, or none.")
            else: log_review(r, sorted(pick), note); ss.pos = min(ss.pos + 1, len(queue) - 1); st.rerun()
        if back: ss.pos = max(ss.pos - 1, 0); st.rerun()
        if nxt: ss.pos = min(ss.pos + 1, len(queue) - 1); st.rerun()
    with right:
        st.markdown("**Most similar confirmed wafers**")
        sims = tri.similar(m)
        ui.gallery([{"map": s["map"], "title": " + ".join(s["labels"]), "note": s["source"]} for s in sims], width=92)


with tab_q: review_queue()
with tab_lot:
    lots = sorted({lot_of(n) for n in ss.names})
    lot = st.selectbox("Lot", lots)
    lr = [r for r in ss.rows if lot_of(r["name"]) == lot]
    counts = {}
    for r in lr:
        for t in r.get("defect_types", r["predicted"]).split(" + "): counts[t] = counts.get(t, 0) + 1
    st.caption("Red ring: flagged for review.")
    st.markdown("**%d wafers.** Calls: %s" % (len(lr), ", ".join("%s %d" % kv for kv in sorted(counts.items(), key=lambda kv: -kv[1]))))
    ui.gallery([{"map": ss.maps[r["index"]], "title": r["name"].split("__")[-1], "flag": flagged(r),
                 "note": r.get("defect_types", r["predicted"]) + (" (reviewed)" if r["name"] in done else "")} for r in lr], width=120)

with tab_log:
    if os.path.exists(LOG):
        rec = list(csv.DictReader(open(LOG)))
        agreed = sum(x["agreed"] == "True" for x in rec)
        st.markdown("**%d reviews saved, model agreed on %d (%.0f%%).** Each map is kept in reviews/maps/ so corrections can be used to retrain." % (len(rec), agreed, 100 * agreed / max(len(rec), 1)))
        st.dataframe(rec[::-1], hide_index=True, width="stretch")
        st.download_button("Download corrections (CSV)", open(LOG, "rb").read(), "corrections.csv", "text/csv")
    else:
        st.info("No reviews saved yet.")
