"""Every page of the app runs without an error, and scoring in chunks gives the same result as scoring at once."""
import os, sys
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "app")]
testing = pytest.importorskip("streamlit.testing.v1")
PAGES = {"streamlit_app.py": "demo batch", "home.py": "demo batch", "views/0_Try_your_own_maps.py": "example files", "views/1_Reviewer_workspace.py": "bin codes",
         "views/2_Trends.py": None, "views/3_Etch_sensors.py": None, "views/4_Process_causes.py": None}


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    at = testing.AppTest.from_file(os.path.join(ROOT, "app", page), default_timeout=120).run()
    assert not at.exception
    if PAGES[page]:
        [b for b in at.button if PAGES[page] in b.label][0].click().run()
        assert not at.exception
        assert not at.error
        assert at.dataframe


@pytest.mark.parametrize("no_review", [True, False])
def test_chunked_scoring_matches(no_review):
    import ui
    from wt_infer_np import Triage
    z = np.load(os.path.join(ROOT, "app", "demo_batch.npz"), allow_pickle=False); maps = [z[k] for k in z.files[:45]]
    tri = Triage(os.path.join(ROOT, "models", "final"), no_review=no_review)
    whole = tri.triage(maps)[0]; parts = [tri.triage(maps[i:i + ui.CHUNK])[0] for i in range(0, len(maps), ui.CHUNK)]
    got = ui.join_scored(parts, no_review)
    assert [r["index"] for r in got] == [r["index"] for r in whole]
    for a, b in zip(got, whole):
        assert a.keys() == b.keys()
        for k in a:   # novelty is a float32 distance (0 to about 20): its last digits depend on the processor and the batch size
            assert a[k] == (pytest.approx(b[k], abs=1e-5, rel=1e-4 if k == "novelty" else 0) if isinstance(b[k], float) else b[k]), k


def test_space_ships_every_file_it_lists():
    """hf_space/index.html, the deploy workflow and the repo must agree, or the hosted demo breaks."""
    import re
    page = open(os.path.join(ROOT, "hf_space", "index.html")).read(); flow = open(os.path.join(ROOT, ".github", "workflows", "deploy_hf_space.yml")).read()
    files = re.findall(r'"((?:app|src|models|reports|\.streamlit)/[^"]+)"', page)
    assert "app/ui.py" in files
    files = [f for f in files if f != ".streamlit/config.toml"]   # made from .streamlit/config.toml by the workflow
    assert "cp .streamlit/config.toml build/app/config.toml" in flow
    for f in files:
        assert os.path.exists(os.path.join(ROOT, f)), f
        assert f in flow or os.path.dirname(f) + "/*" in flow, f
