"""End to end, from tester files to a trend alert, with synthetic wafers only (no dataset needed):
STDF files for 26 lots on two testers -> scoring service (history store) -> trend alerts.
The newest lot on tester B gets an edge-ring problem on 8 of 12 wafers; the alert must name Edge-Ring and tester B,
and must not fire on the clean history before it. Also checks the readers' round trips and the web API.
Run: python -m pytest tests -q   (uses the NumPy engine; set WT_ENGINE=torch to test the full install)"""
import os, sys, numpy as np, pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("WT_ENGINE", "numpy")
import fab_io, triage_service as ts, trends
from results_store import Store

rng = np.random.default_rng(20261217); N = 30


def _disk():
    y, x = np.mgrid[:N, :N]; r = np.hypot(y - (N - 1) / 2, x - (N - 1) / 2); return r, r <= N / 2 - 0.5


def clean():
    r, d = _disk(); m = np.where(d, 1, 0); m[d & (rng.random((N, N)) < 0.02)] = 2; return m


def ring():
    m = clean(); r, d = _disk(); m[d & (r > N / 2 - 2.6)] = 2; return m


def bins(m):   # pass = bin 1; fails spread over bins 5 and 7 so bin bookkeeping is exercised
    b = np.where(m == 2, np.where(rng.random(m.shape) < 0.5, 5, 7), 1); b[m == 0] = 0; return b


@pytest.fixture(scope="module")
def history(tmp_path_factory):
    d = tmp_path_factory.mktemp("e2e"); files = []
    for i in range(26):
        tester = "B" if i % 2 else "A"; bad = i == 25
        maps = [ring() if bad and w < 8 else clean() for w in range(12)]
        p = d / f"lot{i:02d}.stdf"
        fab_io.write_stdf(str(p), [(str(w + 1), m, bins(m)) for w, m in enumerate(maps)], lot=f"L{i:03d}", product="P30", tester=tester, t0=1797500000 + 3600 * i)
        files.append(str(p))
    s = ts.settings(); s["db"] = str(d / "history.sqlite")
    _, res = ts.score_files(files, s)
    return s, res, Store(s["db"]).rows()


def test_every_wafer_is_stored(history):
    s, res, rows = history
    assert len(res) == len(rows) == 26 * 12
    assert {r["tester"] for r in rows} == {"A", "B"} and {r["product"] for r in rows} == {"P30"}


def test_calls(history):
    _, res, _ = history
    bad = [r for r in res if r["lot"] == "L025"][:8]; good = [r for r in res if r["lot"] != "L025"]
    assert all("Edge-Ring" in r["defect_types"] for r in bad)
    assert sum(r["defect_types"] != "none" for r in good) <= 0.02 * len(good)


def test_alert_names_type_and_tester(history):
    _, _, rows = history
    a = trends.compute_alerts(rows)["alerts"]
    assert any(x["defect_type"] == "Edge-Ring" and x["group"] == "tester" and x["value"] == "B" for x in a)
    assert all(x["defect_type"] == "Edge-Ring" for x in a)


def test_no_alert_before_the_problem(history):
    _, _, rows = history
    assert trends.compute_alerts([r for r in rows if r["lot"] != "L025"])["alerts"] == []


def _crop(m):   # readers keep the bounding box of the dies only
    ys, xs = np.nonzero(m); return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def test_round_trips(tmp_path):
    m = _crop(ring()); b = bins(m)
    fab_io.write_stdf(str(tmp_path / "a.stdf"), [("1", m, b)], lot="L1", product="P", tester="T")
    w = fab_io.read_stdf(str(tmp_path / "a.stdf"))[0]
    assert (w.map == m).all() and w.meta["lot"] == "L1" and w.meta["tester"] == "T"
    r = ts.score_wafers([w], dict(ts.settings(), db=None), store=False)[0]
    fab_io.write_e142(str(tmp_path / "a.xml"), w, r); w2 = fab_io.read_e142(str(tmp_path / "a.xml"))[0]
    assert (w2.map == m).all()
    with open(tmp_path / "a.csv", "w") as f:
        f.write("x,y,bin\n" + "".join(f"{x},{y},{b[y, x]}\n" for y, x in zip(*np.nonzero(m))))
    w3 = fab_io.read_csv(str(tmp_path / "a.csv"))[0]
    assert ((w3.map == 2).sum()) == (m == 2).sum()


def test_api(history, tmp_path, monkeypatch):
    pytest.importorskip("fastapi"); pytest.importorskip("httpx")
    monkeypatch.setenv("WT_DB", history[0]["db"]); monkeypatch.setenv("WT_API_KEY", "k")
    from fastapi.testclient import TestClient
    import importlib, api; importlib.reload(api); c = TestClient(api.app)
    assert c.get("/v1/alerts").status_code == 401
    al = c.get("/v1/alerts", headers={"X-API-Key": "k"}).json()["alerts"]
    assert any(x["defect_type"] == "Edge-Ring" for x in al)
    fab_io.write_stdf(str(tmp_path / "x.stdf"), [("1", ring())], lot="LX", product="P30", tester="A")
    r = c.post("/v1/score", headers={"X-API-Key": "k"}, files={"file": ("x.stdf", open(tmp_path / "x.stdf", "rb").read())})
    assert r.status_code == 200 and "Edge-Ring" in r.json()["results"][0]["defect_types"]
