"""Process-cause suggestions and commonality analysis, on a synthetic history with a planted bad tool."""
import os, sys, random, pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src"))
import process_causes, commonality, trends


def test_every_type_has_suggestions():
    for t in trends.TYPES:
        s = process_causes.suggest(t)
        assert len(s) >= 2 and all(x["area"] in process_causes.AREAS for x in s), t
    assert [x["defect_type"] for x in process_causes.suggest("Center + Scratch")][-1] == "Scratch"
    assert "CMP" in process_causes.one_line("Scratch")


@pytest.mark.parametrize("step,area", [("Oxide CMP", "CMP"), ("Poly etch", "Etch"), ("M1 PVD", "Deposition"), ("Probe", "Test"),
                                       ("Coat and expose", "Lithography"), ("RTP anneal", "Thermal"), ("Sorter", "Handling"), ("XYZ", None)])
def test_area_of_step(step, area):
    assert process_causes.area_of_step(step) == area


def _world(plant, seed=1, n_lots=200):
    rng = random.Random(seed); rows = []; routes = {}
    for i in range(n_lots):
        lot = f"L{i:03d}"
        routes[lot] = [("Etch", rng.choice(["E1", "E2", "E3"]), rng.choice(["A", "B"]), "Etch"),
                       ("CMP", rng.choice(["C1", "C2"]), "", "CMP"), ("Clean", rng.choice(["W1", "W2", "W3"]), "", "Wet clean")]
        bad = plant and routes[lot][1][1] == "C2"
        for w in range(20):
            p = 0.25 if bad else 0.02
            rows.append({"lot": lot, "wafer": str(w), "start_time": f"2026-01-01T{i:05d}", "defect_types": "Scratch" if rng.random() < p else "none"})
    return rows, routes


def test_finds_planted_tool():
    rows, routes = _world(True)
    r = commonality.analyse(rows, routes, "Scratch")
    assert r["suspects"] and r["suspects"][0]["name"] == "CMP: C2"
    assert r["suspects"][0]["fits_shape"]   # CMP is a usual area for Scratch
    assert all(s["step"] == "CMP" for s in r["suspects"])


def test_no_suspect_without_cause():
    hits = sum(bool(commonality.analyse(*_world(False, seed=s), "Scratch")["suspects"]) for s in range(10))
    assert hits <= 1


def test_read_routes_csv_and_missing_columns():
    R = commonality.read_routes("lot,step,tool,chamber\nL1,Poly etch,ETCH-02,B\nL1,Oxide CMP,CMP-01,\n")
    assert R["L1"][0] == ("Poly etch", "ETCH-02", "B", "Etch") and R["L1"][1][3] == "CMP"
    with pytest.raises(ValueError):
        commonality.read_routes("lot,machine\nL1,X\n")


def test_demo_routes_find_planted_cause():
    from results_store import Store
    rows = Store(os.path.join(ROOT, "app", "demo_history.sqlite")).rows()
    R = commonality.read_routes(os.path.join(ROOT, "app", "demo_routes.csv"))
    res = commonality.analyse_all(rows, R)
    assert res["Edge-Loc"]["suspects"][0]["name"] == "Poly etch: ETCH-02 chamber B"
    assert sum(len(v["suspects"]) for v in res.values()) == 1   # nothing else is flagged


def test_page_runs():
    st_testing = pytest.importorskip("streamlit.testing.v1")
    at = st_testing.AppTest.from_file(os.path.join(ROOT, "app", "pages", "4_Process_causes.py"), default_timeout=60).run()
    assert not at.exception
    assert any("ETCH-02 chamber B" in e.value for e in at.error)
