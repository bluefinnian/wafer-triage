"""Broken and unusual files get a clear message or are read correctly. They never crash a page and never turn into a
wrong map without a word."""
import io, os, struct, sys
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "app")]
import commonality, fab_io, table_text

y, x = np.mgrid[:26, :26]
GOOD = ((y - 12.5) ** 2 + (x - 12.5) ** 2 < 169).astype(np.uint8)
SPOT = GOOD.copy(); SPOT[5:9, 5:9] = 2


def npz(**arrays):
    f = io.BytesIO(); np.savez(f, **arrays); return f.getvalue()


def die_list(m=SPOT, ok="1", bad="0", sep=","):
    return "\n".join([sep.join(["x", "y", "pass"])] + [sep.join([str(j), str(i), ok if m[i, j] == 1 else bad]) for i, j in zip(*np.nonzero(m))])


CSV = die_list()
STDF_DIR = os.path.join(ROOT, "app", "demo_bins"); STDF = open(os.path.join(STDF_DIR, sorted(os.listdir(STDF_DIR))[0]), "rb").read()


@pytest.mark.parametrize("data", [
    b"\xef\xbb\xbf" + CSV.encode(), CSV.encode("utf-16"), die_list(sep=";").encode(), die_list(sep="\t").encode(), CSV.upper().encode(),
    die_list(ok="PASSED", bad="FAILED").encode(), die_list(ok="1.0", bad="0.0").encode(), (CSV + "\n,,\n\n").encode()],
    ids=["bom", "utf16", "semicolon", "tab", "upper", "words", "floats", "blank rows"])
def test_csv_variants_read_the_same(data):
    (w,), notes = fab_io.read_upload("a.csv", data)
    assert (w.map == SPOT[np.ix_(SPOT.any(1), SPOT.any(0))]).all() and not notes


@pytest.mark.parametrize("name,data,says", [
    ("a.csv", CSV + "\n3,,1", "line %d: y" % (CSV.count("\n") + 2)), ("a.csv", CSV + "\n3,nan,1", "not a number"), ("a.csv", CSV + "\n3,3,maybe", "maybe"),
    ("a.csv", CSV + "\n2000000000,2000000000,1", "too large"), ("a.csv", CSV + "\n60000,60000,1", "too large"), ("a.csv", "", "no wafer maps"),
    ("a.csv", bytes(range(256)), "binary"), ("a.xml", b"<MapData><Layouts>", "not complete XML"), ("a.xml", b"<a/>", "no wafer maps"),
    ("a.stdf", STDF[:3000], "middle of wafer"), ("a.npz", b"hello", "not a .npz"), ("a.npz", npz(), "no arrays"), ("a.npz", npz(a=np.ones(5)), "1 dimension"),
    ("a.npz", npz(a=np.ones((3, 4, 5))), "3 dimensions"), ("a.npz", npz(a=np.zeros((0, 5))), "no dies"), ("a.npz", npz(a=GOOD * 0), "no dies"),
    ("a.npz", npz(a=SPOT * 0.7), "other than"), ("a.npz", npz(a=SPOT.astype(int) * 256 + 1), "other than"), ("a.npz", npz(a=np.where(GOOD == 0, np.nan, SPOT)), "other than"),
    ("a.npz", npz(a=SPOT == 2), "true/false"), ("a.npz", npz(a=np.array([[None, 1]], object)), "Python objects"), ("a.npz", npz(a=SPOT)[:200], "not a .npz")])
def test_unreadable_files_say_why(name, data, says):
    with pytest.raises(ValueError, match=says): fab_io.read_upload(name, data.encode() if isinstance(data, str) else data)


def test_partly_readable_files_say_what_is_missing():
    whole, notes = fab_io.read_upload("a.stdf", STDF); assert not notes
    got, notes = fab_io.read_upload("a.stdf", STDF[:-600])
    assert len(got) == len(whole) - 1 and "middle of wafer" in notes[0]
    got, notes = fab_io.read_upload("a.npz", npz(good=SPOT.astype(float), wrong=np.ones(3)))
    assert len(got) == 1 and (got[0].map == SPOT).all() and "'wrong'" in notes[0]


def test_route_and_text_variants():
    want = commonality.read_routes("lot,step,tool\nL1,Etch,E1\n")
    assert commonality.read_routes("Lot;Step;Tool\nL1;Etch;E1\n".encode("utf-16")) == want
    for bad in (b"", b"lot,step,area"):
        with pytest.raises(ValueError, match="missing: "): commonality.read_routes(bad)
    assert table_text.decode("caf\u00e9".encode("cp1252")) == "caf\u00e9"


def test_picture_that_cannot_be_opened():
    import image_map
    with pytest.raises(ValueError, match="not a picture"): image_map.read_image(b"\x89PNGjunk")


def test_wafer_without_failing_dies_is_clean():
    from wt_infer_np import Triage
    full = np.ones((26, 26), np.uint8)   # the CNN alone gives this one a 99.7% defect probability
    for no_review in (True, False):
        r = Triage(os.path.join(ROOT, "models", "final"), no_review=no_review).triage([full])[0][0]
        assert (r["predicted"], r["defect_types"], r["p_any_defect"], r["confidence"]) == ("clean", "none", 0.0, 1.0)


# ---------------------------------------------------------------- the pages
testing = pytest.importorskip("streamlit.testing.v1")


def page(name): return testing.AppTest.from_file(os.path.join(ROOT, "app", name), default_timeout=120).run()


def upload(at, *files):
    up = at.file_uploader[0]; up.set_value([(n, d, "") for n, d in files] if up.accept_multiple_files else (files[0] + ("",) if files else None)); at.run()
    assert not at.exception, at.exception[0].message
    return at


def click(at, label):
    [b for b in at.button if label in b.label][0].click().run(); assert not at.exception
    return at


def test_home_reports_bad_batches():
    at = page("home.py")
    for data in (b"hello", npz(), npz(a=np.ones(5)), npz(a=np.zeros((0, 5)))): assert upload(at, ("a.npz", data)).error
    at = upload(at, ("a.npz", npz(ok=SPOT.astype(float), wrong=np.ones(5))))
    assert "wrong" in at.error[0].value and len(at.dataframe[0].value) == 1


def test_own_maps_scores_once_and_keeps_same_named_files_apart(monkeypatch):
    at = upload(page("views/0_Try_your_own_maps.py"), ("a.csv", CSV.encode()), ("a.csv", die_list(GOOD).encode()), ("d.npz", npz(a=SPOT)), ("d.npz", npz(a=GOOD)), ("e.npz", npz(a=np.ones((3, 4, 5)))))
    t = at.dataframe[0].value; assert list(t["wafer"]) == ["a/1", "a/2", "d/a", "d/a (2)"] and len(at.error) == 1
    import ui
    monkeypatch.setattr(ui, "score", lambda *a: pytest.fail("scored again on a rerun"))
    assert not at.run().exception


def test_reviewer_does_not_mix_up_batches(tmp_path, monkeypatch):
    name = "views/1_Reviewer_workspace.py"; src = open(os.path.join(ROOT, "app", name)).read()
    line = 'REV = os.path.join(ROOT, "reviews")'; assert line in src   # keep test reviews out of the repo
    f = tmp_path / "a" / "b" / "page.py"; f.parent.mkdir(parents=True)
    f.write_text(src.replace(line, "REV = %r" % str(tmp_path / "reviews")).replace("ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))", "ROOT = %r" % ROOT))
    at = testing.AppTest.from_file(str(f), default_timeout=120).run()
    shown = lambda: at.subheader[0].value
    ring = GOOD.copy(); ring[(GOOD == 1) & ((y - 12.5) ** 2 + (x - 12.5) ** 2 > 110)] = 2
    upload(at, ("a.npz", npz(L__1=SPOT))); click(at, "Accept"); assert any("Already reviewed" in i.value for i in at.info)
    upload(at, ("b.npz", npz(L__1=ring))); assert not at.info                          # same wafer name, not reviewed yet
    upload(at, ("b.npz", npz(L__7=SPOT))); assert shown() == "L / 7"                   # same file name, new content
    upload(at, ("b.npz", npz(L__7=SPOT)), ("bad.xml", b"<a>")); assert at.error and shown() == "L / 7"
    upload(at, ("c.npz", npz(L__1=SPOT, M__1=SPOT)), ("d.npz", npz(L__1=ring))); click(at, "Accept")
    assert {t.value for t in at.info} == set()                                         # two wafers called L__1 stay apart
    upload(at); assert any("demo batch" in b.label for b in at.button)                 # files removed: back to the start


def test_reviewer_shows_lots_when_nothing_is_flagged():
    at = page("views/1_Reviewer_workspace.py"); z = np.load(os.path.join(ROOT, "app", "demo_batch.npz"))
    from wt_infer_np import Triage
    maps = {k: z[k] for k in z.files[:40]}; rows = Triage(os.path.join(ROOT, "models", "final"), no_review=True).triage(list(maps.values()))[0]
    ok = [list(maps)[r["index"]] for r in rows if r["predicted"] == "none" and r["reason"] == "model"][:2]; assert ok
    upload(at, ("ok.npz", npz(**{k: maps[k] for k in ok}, no_fails=GOOD)))
    assert "Nothing flagged" in at.success[0].value and at.selectbox


def test_etch_csv_variants():
    from etch_np import SENSOR_NAMES
    at = page("views/3_Etch_sensors.py"); at.radio[0].set_value("Upload my own sensor files").run()
    table = "\n".join([", ".join(SENSOR_NAMES).upper()] + [", ".join(str(i + j) for j in range(6)) for i in range(40)])
    upload(at, ("a.csv", table.encode())); assert len(at.dataframe) == 1   # scored (the verdict itself is a coloured box)
    for bad in (table + "\ninf,1,1,1,1,1", table + "\na,b,c,d,e,f", table.split("\n")[0], ""):
        upload(at, ("a.csv", bad.encode())); assert at.error and not at.dataframe
    upload(at, ("a.csv", table.encode()), ("b.csv", table.encode())); assert "One wafer at a time" in at.error[0].value


def test_trends_accepts_mixed_time_formats(tmp_path, monkeypatch):
    from results_store import Store
    db = str(tmp_path / "h.sqlite"); monkeypatch.setenv("WT_DB", db)
    Store(db).add([{"lot": "A", "start_time": "2026-01-01T00:00:00+00:00"}, {"lot": "B", "start_time": "2026-01-02 08:30"}, {"lot": "C", "start_time": "week 3"}])
    assert not page("views/2_Trends.py").exception
