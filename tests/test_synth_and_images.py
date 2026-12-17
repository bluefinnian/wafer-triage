"""Synthetic generator and picture reader: codes, labels, determinism, and a picture round trip."""
import io, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from synth_wafer import Generator, DEFECTS, EXCLUSIVE


def test_generator_codes_and_labels():
    g = Generator(seed=1)
    for c in DEFECTS + ["none"]:
        m, lab, p = g.wafer([] if c == "none" else [c])
        assert set(np.unique(m)) <= {0, 1, 2} and (m > 0).sum() == p["n_die"] and (m == 2).sum() == p["n_fail"]
        assert lab == ([] if c == "none" else [c])
    for _ in range(300):
        t = g.random_types(p_mixed=1.0)
        assert 2 <= len(t) <= 4 and not any(e <= set(t) for e in EXCLUSIVE) and "Near-full" not in t and "Random" not in t


def test_generator_is_deterministic():
    a = Generator(seed=7).wafer(["Scratch", "Loc"]); b = Generator(seed=7).wafer(["Scratch", "Loc"])
    assert np.array_equal(a[0], b[0]) and a[2] == b[2]


def test_picture_round_trip():
    from PIL import Image
    from image_map import read_image
    m, _, _ = Generator(seed=3).wafer(["Edge-Loc"], grid=(30, 32), contrast=0.9)
    r = np.flatnonzero(m.any(1)); c = np.flatnonzero(m.any(0)); m = m[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
    pal = np.array([[255, 255, 255], [46, 160, 67], [214, 48, 49]], np.uint8)
    b = io.BytesIO(); Image.fromarray(np.pad(np.kron(pal[m], np.ones((6, 6, 1), np.uint8)), ((20, 20), (20, 20), (0, 0)), constant_values=255)).save(b, "PNG")
    got, info = read_image(b.getvalue())
    assert got.shape == m.shape and (got == m).all(), info
