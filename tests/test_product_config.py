"""Per-product settings and bin handling: good bins, sensitivity levels, bin names, bin pattern, alert overrides."""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("WT_ENGINE", "numpy")
import fab_io, triage_service as ts, trends
from product_config import ProductConfig
from bin_pattern import pattern_bins
from test_end_to_end import clean, ring

CFG = {"default": {"good_bins": [1], "bin_names": {"7": "Continuity"}},
       "products": {"LOOSE": {"good_bins": [1, 2]}, "STRICT": {"sensitivity": "strict", "alerts": {"min_count": 50}},
                    "LENIENT": {"sensitivity": "lenient"}}}


def _settings(tmp_path):
    p = tmp_path / "pc.json"; p.write_text(json.dumps(CFG)); return dict(ts.settings(), db=None, product_config=str(p))


def test_config_merging(tmp_path):
    pc = ProductConfig("", os.path.join(ROOT, "models", "final"))
    assert pc.checker_threshold("anything") is None
    p = tmp_path / "pc.json"; p.write_text(json.dumps(CFG)); pc = ProductConfig(str(p), os.path.join(ROOT, "models", "final"))
    assert pc.good_bins("LOOSE") == {1, 2} and pc.good_bins("OTHER") == {1}
    assert pc.bin_name("LOOSE", 7) == "Continuity"
    assert pc.checker_threshold("STRICT") < pc.checker_threshold("LENIENT")
    assert pc.alert_cfg("STRICT", trends.CFG)["min_count"] == 50 and pc.alert_cfg("OTHER", trends.CFG) == trends.CFG
    p.write_text(json.dumps({"products": {"A": {"sensitivty": "strict"}}}))
    try: ProductConfig(str(p)); assert False, "typo must be refused"
    except ValueError: pass


def test_good_bins_per_product(tmp_path):
    s = _settings(tmp_path); m = clean(); b = np.where(m == 2, 2, 1); b[m == 0] = 0   # every fail is bin 2
    for prod, expect_fail in [("LOOSE", 0), ("OTHER", int((m == 2).sum()))]:
        f = tmp_path / f"{prod}.stdf"; fab_io.write_stdf(str(f), [("1", m, b)], lot="L", product=prod, tester="T")
        _, res = ts.score_files([str(f)], s, store=False)
        assert res[0]["n_fail"] == expect_fail


def test_sensitivity_changes_calls(tmp_path):
    s = _settings(tmp_path); tri = ts.triage_model(s); own = tri.checker_threshold
    rng = np.random.default_rng(3); maps = []
    for _ in range(60):   # borderline wafers: a small, weak edge cluster
        m = clean(); yy, xx = np.nonzero(m == 1); k = rng.integers(len(yy)); y, x = np.mgrid[:m.shape[0], :m.shape[1]]
        d = np.hypot(y - yy[k], x - xx[k]) < rng.uniform(1.5, 4)
        m[d & (m > 0) & (rng.random(m.shape) < 0.5)] = 2; maps.append(m)
    n = {}
    for prod in ["STRICT", "OTHER", "LENIENT"]:
        ws = [fab_io.Wafer(m.copy(), np.where(m == 2, 5, 1), {"product": prod, "bin_kind": "hard_bin"}) for m in maps]
        n[prod] = sum(r["predicted"] != "none" for r in ts.score_wafers(ws, s, store=False))
    assert n["STRICT"] >= n["OTHER"] >= n["LENIENT"] and n["STRICT"] > n["LENIENT"]
    assert tri.checker_threshold == own   # restored after scoring


def test_bin_pattern_and_names(tmp_path):
    s = _settings(tmp_path); m = ring(); b = np.where(m == 2, 5, 1); r_ = (m == 2)
    y, x = np.mgrid[:m.shape[0], :m.shape[1]]; edge = r_ & (np.hypot(y - (m.shape[0] - 1) / 2, x - (m.shape[1] - 1) / 2) > m.shape[0] / 2 - 2.6)
    b[edge] = 7
    pb = pattern_bins(m, b, lambda v: {7: "Continuity"}.get(v, ""))
    assert pb["rows"][0]["bin"] == 7 and "Continuity" in pb["sentence"]
    res = ts.score_wafers([fab_io.Wafer(m, b, {"product": "OTHER", "bin_kind": "hard_bin"})], s, store=False)[0]
    assert "7 Continuity" in res["bin_summary"] and "Continuity" in res["bin_note"]


def test_alert_override_per_product():
    rows = []
    for i in range(26):
        for w in range(12):
            bad = i == 25 and w < 8
            rows.append({"lot": f"L{i}", "product": "STRICT", "tester": "", "start_time": "%04d" % i, "defect_types": "Edge-Ring" if bad else "none"})
    base = trends.compute_alerts(rows)["alerts"]; assert any(a["group"] == "product" for a in base)
    over = trends.compute_alerts(rows, trends.CFG, lambda p: dict(trends.CFG, min_count=50))["alerts"]
    assert not any(a["group"] == "product" for a in over) and any(a["group"] == "all" for a in over)
