"""The one-command pilot report: right counts against engineer decisions, and nothing private in the files meant to be sent."""
import csv, gzip, os, re, sys, numpy as np, pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("WT_ENGINE", "numpy")
import fab_io, pilot_report as pr, triage_service as ts
from test_end_to_end import clean, ring

SECRETS = ["ZQX", "KESTREL", "HERON", "PROBER", "secretfile", "qq-hold", "2026-", "30x30", "2027-"]


def _rows(path): return list(csv.DictReader(open(path, encoding="utf-8-sig")))


def _sent(folder):
    d = folder / pr.OUT_NAME / "send"; assert sorted(os.listdir(d)) == ["pilot_report.csv", "pilot_report.html"]
    return {f: (d / f).read_text(encoding="utf-8-sig") for f in os.listdir(d)}


def _count(folder, section, measure, product="All", setting=None):
    got = [int(r["count"]) for r in _rows(folder / pr.OUT_NAME / "send" / "pilot_report.csv")
           if (r["section"], r["measure"], r["product"]) == (section, measure, product) and setting in (None, r["setting"])]
    assert len(got) == 1; return got[0]


@pytest.fixture()
def fab(tmp_path):
    """8 lots of 6 wafers on two products; wafers 1 and 2 of every lot have an edge ring. One lot is gzipped, one file is junk,
    one has a die grid the tool does not know, one is a copy."""
    for i in range(8):
        p = tmp_path / ("secretfile%d.stdf" % i); prod = "KESTREL" if i < 5 else "HERON"
        fab_io.write_stdf(str(p), [("%02d" % (w + 1), ring() if w < 2 else clean()) for w in range(6)], lot="ZQX%d" % i, product=prod, tester="PROBER%d" % (i % 2), t0=1797500000 + 86400 * i)
    (tmp_path / "sub").mkdir(); (tmp_path / "sub" / "copy.stdf").write_bytes((tmp_path / "secretfile0.stdf").read_bytes())
    p = tmp_path / "secretfile7.stdf"; (tmp_path / "secretfile7.stdf.gz").write_bytes(gzip.compress(p.read_bytes())); p.unlink()
    (tmp_path / "notes.txt").write_text("ZQX3 looked odd\n")
    m = np.ones((7, 91), int); m[3, 5] = 2
    fab_io.write_stdf(str(tmp_path / "odd.stdf"), [("01", m)], lot="ZQXODD", product="HERON", tester="PROBER1")
    return tmp_path


def _fill(fab, call):
    p = fab / pr.OUT_NAME / pr.CALLS_NAME; rows = _rows(p)
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["lot", "wafer", "engineer_call"])
        for r in rows: w.writerow([r["lot"], r["wafer"], call(r["lot"], int(r["wafer"]))])
    return p


def test_two_runs_of_the_same_command(fab):
    before = {p: p.read_bytes() for p in fab.rglob("*") if p.is_file()}
    pr.main([str(fab)])
    assert _count(fab, "wafers", "wafers") == 49 and _count(fab, "wafers", "flagged") == 16 and _count(fab, "wafers", "not_judged") == 1
    assert _count(fab, "run", "repeats") == 6 and _count(fab, "run", "files_not_read") == 1
    assert _count(fab, "engineers", "engineers_flagged") == 0 and "No engineer decisions" in _sent(fab)["pilot_report.html"]
    # engineers agree, except: wafer 1 of ZQX0 passed, wafer 6 of ZQX1 and ZQX6 held, ZQX5 not looked at
    def call(lot, w):
        if lot == "ZQXODD": return "scrap"
        if lot == "ZQX5": return ""
        if (lot, w) == ("ZQX0", 1): return "ok"
        if (lot, w) in (("ZQX1", 6), ("ZQX6", 6)): return "qq-hold"
        return "Edge Ring" if w <= 2 else "none"
    filled = _fill(fab, call); text = filled.read_bytes()
    pr.main([str(fab), "--code", "QQ-HOLD=flag"])
    assert filled.read_bytes() == text, "the engineers' file must not be overwritten"
    want = {"engineers_flagged": 13 + 2 + 1, "both_flagged": 13, "missed": 2, "flagged_not_judged": 1, "engineers_passed": 27, "false_alarms": 1, "both_passed": 26, "passed_not_judged": 0}
    assert {k: _count(fab, "engineers", k) for k in want} == want
    assert _count(fab, "engineers", "missed", "PROD-A") == 1 and _count(fab, "engineers", "missed", "PROD-B") == 1
    assert _count(fab, "by_setting", "missed", setting="default") == 2
    assert _count(fab, "pattern_names", "Edge-Ring: same") + _count(fab, "pattern_names", "Edge-Ring: partly") + _count(fab, "pattern_names", "Edge-Ring: different") == 13
    keep = fab / pr.OUT_NAME / "keep_private"; cases = _rows(keep / "disagreements.csv")
    assert [(r["lot"], r["wafer"]) for r in cases] == [("ZQX1", "06"), ("ZQX6", "06"), ("ZQX0", "01")]
    assert {r["code"]: r["real name"] for r in _rows(keep / "names.csv")}["PROD-A"] == "KESTREL"
    # nothing private in what is sent, and no pictures or scripts in it either
    for name, t in _sent(fab).items():
        for s in SECRETS: assert s.lower() not in t.lower(), "%s found in %s" % (s, name)
        assert not re.search(r"<(img|svg|canvas|script|link)|data:|https?:", t)
    assert "Cases where they disagreed" in _sent(fab)["pilot_report.html"]
    pr.main([str(fab), "--code", "qq-hold=flag", "--counts-only"]); assert "Cases where they disagreed" not in _sent(fab)["pilot_report.html"]
    out2 = fab.parent / (fab.name + "_out"); pr.main([str(fab), "--out", str(out2)])     # an earlier report is not input
    assert "run,All,,files_not_read,1\n" in (out2 / "send" / "pilot_report.csv").read_text(encoding="utf-8-sig")
    assert all(p.read_bytes() == b for p, b in before.items()), "input files must not change"


def test_levels_match_scoring_every_wafer():
    rng = np.random.default_rng(5); y, x = np.mgrid[:30, :30]; disk = np.hypot(y - 14.5, x - 14.5) <= 14.5; W = []
    for i in range(60):                                   # rings from absent to strong, so that levels differ
        m = np.where(disk, 1, 0); r = np.hypot(y - 14.5, x - 14.5); m[disk & (rng.random(m.shape) < 0.03 + (r > 12.5) * i / 100)] = 2
        W.append(fab_io.Wafer(m.astype(np.uint8), m, {"bin_kind": "pass_fail"}))
    s = dict(ts.settings(), db=None, no_review=True); tri, pc = ts.triage_model(s), ts.product_config(s); got = pr.flagged_by_level(tri, W, pc)
    n = []
    for level in pr.LEVELS:
        rows = ts._triage_by_product(tri, W, pr._Level(None if level == "default" else pc.levels[level]))
        assert [level in g for g in got] == [pr.status(r["predicted"]) == "flagged" for r in rows]; n.append(sum(level in g for g in got))
    assert n[0] > n[-1]


def test_engineer_words_and_wafer_names():
    m = pr._meaning
    assert m("OK", {}) == ("pass", set()) and m("edge ring", {}) == ("flag", {"Edge-Ring"}) and m("Scratch + Loc", {}) == ("flag", {"Scratch", "Loc"})
    assert m("E7", {}) is None and m("E7", pr.parse_codes(["e7=Donut"])) == ("flag", {"Donut"}) and m("1", {}) is None
    with pytest.raises(ValueError): pr.parse_codes(["E7=whatever"])
    rows = [{"lot": "L07", "wafer": w} for w in ("L07-01", "L07-02", "L07-03")]
    calls = [("L07", "1", ("pass", set()), "ok"), ("l07", "W02", ("pass", set()), "ok"), ("L07", "2", ("flag", {"Loc"}), "Loc"), ("L07", "9", ("pass", set()), "ok")]
    assert pr.attach_calls(rows, calls) == 1
    assert [r.get("engineer") for r in rows] == [("pass", set()), ("flag", {"Loc"}), None]


def test_clear_errors(fab, tmp_path_factory):
    d = tmp_path_factory.mktemp("calls"); bad = d / "c.csv"; bad.write_text("lot,wafer,engineer_call\nZQX0,01,XJ9\n")
    with pytest.raises(SystemExit, match='XJ9.*(?s:.)*--code "XJ9=flag"'): pr.main([str(fab), "--engineer", str(bad)])
    bad.write_text("lot;wafer;decision\nNOPE;01;hold\n")
    with pytest.raises(SystemExit, match="None of the 1 engineer decisions match"): pr.main([str(fab), "--engineer", str(bad)])
    empty = tmp_path_factory.mktemp("empty")
    with pytest.raises(SystemExit, match="No wafer maps"): pr.main([str(empty)])
