"""The second check of no-reviewer mode: its NumPy copy, its gate, and the shared scan statistics."""
import json, os, sys
import numpy as np, pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(ROOT, "src"))
import wt_infer_np, wt_scan
MD = os.path.join(ROOT, "models", "final")


@pytest.fixture(scope="module")
def maps():
    z = np.load(os.path.join(ROOT, "app", "demo_batch.npz"), allow_pickle=False); return [z[k] for k in z.files[:80]]


@pytest.fixture(scope="module")
def tri(): return wt_infer_np.Triage(MD, no_review=True)


def probs(tri, maps): return tri.score(np.stack([wt_infer_np.resize32(m) for m in maps]))[0]


def test_scan_finds_a_cluster():
    yy, xx = np.mgrid[:41, :41]; good = np.where(np.hypot(yy - 20, xx - 20) <= 20, 1, 0); rng = np.random.default_rng(0)
    noise = np.where((good > 0) & (rng.random(good.shape) < .05), 2, good); blob = noise.copy(); blob[8:13, 24:29] = 2
    k = wt_scan.NAMES.index("square0.1_z")
    assert wt_scan.scan(blob)[k] > 2 * wt_scan.scan(noise)[k]
    assert len(wt_scan.scan(noise)) == len(wt_scan.NAMES) and not wt_scan.scan(good).any() and not wt_scan.scan(np.zeros((9, 9))).any()


def test_second_check_only_removes_suspects_and_scores_alone_or_in_a_batch(tri, maps):
    P = probs(tri, maps); s = tri.defect_score(maps, P); assert ((s >= 0) & (s <= 1)).all() and (s >= tri.checker_threshold).any()
    second, tri.check2 = tri.check2, None
    try: first = tri.defect_score(maps, P)
    finally: tri.check2 = second
    assert (s[first < second["gate"]] == 0).all() and (first < second["gate"]).any()
    for i in (0, 7, 40): assert np.isclose(tri.defect_score(maps[i:i + 1], P[i:i + 1])[0], s[i], atol=1e-6)


def test_numpy_copy_matches_pytorch(tri, maps):
    pytest.importorskip("torch"); import wt_infer
    P = probs(tri, maps); a, b = tri.defect_score(maps, P), wt_infer.Triage(MD, no_review=True).defect_score(maps, P)
    assert np.allclose(a, b, atol=1e-5)


def test_default_sensitivity_is_the_shipped_threshold(tri):
    lv = json.load(open(os.path.join(MD, "sensitivity.json")))["levels"]
    assert lv["default"]["checker_threshold"] == tri.checker_threshold
    assert lv["strict"]["checker_threshold"] < lv["default"]["checker_threshold"] < lv["relaxed"]["checker_threshold"]
