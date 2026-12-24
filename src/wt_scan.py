"""Scan statistics of one wafer map (codes 0 off-wafer, 1 good, 2 fail), used by the second check (fit_second_check.py).
They ask the question a flagged good wafer raises: is any part of the map failing more than chance would give, for this
wafer's own failing rate? NumPy only, so the PyTorch engine, the service and the in-browser demo share this one copy.

z = (failing dies in the window - expected) / binomial standard deviation, where the expected rate comes from the dies
outside the window. Window sizes are shares of the wafer diameter (in dies), so the same feature means the same thing
on a 25x27 and a 200x200 grid."""
import numpy as np

SQUARES, WITH_RADIUS = (0, .1, .17, .27, .4), (.1, .27)      # window side as a share of the diameter (at least 3 dies)
LINES, WIDTHS = (.15, .3, .6), (1.5, 3.)                     # line length as a share of the diameter, width in dies
ANGLES = [(np.sin(t), np.cos(t)) for t in np.arange(12) * np.pi / 12]
NAMES = []
for s in SQUARES: NAMES += ["square%g_z" % s, "square%g_rate" % s] + (["square%g_r" % s] if s in WITH_RADIUS else [])
NAMES += ["line%g_w%g_%s" % (a, b, c) for a in LINES for b in WIDTHS for c in ("z", "rate")]
NAMES += ["ring%d_rel_rate" % k for k in range(6)] + ["rim_max_rate", "rim_median_rate", "rim_min_rate", "rim_share_over_2x"]


def _box(a, k):
    """Sum of a over the k x k window centred on every cell (k odd)."""
    r = k // 2; c = np.pad(a, ((r + 1, r), (r + 1, r))).cumsum(0).cumsum(1)
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


def scan(m):
    m = np.asarray(m); w = m > 0; f = m == 2; n, nf = int(w.sum()), int(f.sum()); out = []
    if n == 0 or nf == 0: return np.zeros(len(NAMES), np.float32)
    p = nf / n; yy, xx = np.nonzero(w); cy, cx = yy.mean(), xx.mean(); diam = np.sqrt(4 * n / np.pi)
    ay, ax = np.ptp(yy) / 2 + .5, np.ptp(xx) / 2 + .5
    r = np.sqrt(((yy - cy) / ay) ** 2 + ((xx - cx) / ax) ** 2); ff = f[yy, xx]; wi, fi = w.astype(np.int32), f.astype(np.int32)

    def top(F, N, least):
        """Highest z over windows holding at least `least` dies: (z, failing rate there, flat index)."""
        q = (np.maximum(nf - F, 0) + .5) / (np.maximum(n - N, 0) + 1)
        z = np.where(N >= least, (F - N * q) / np.sqrt(N * q * (1 - q) + .25), -9.); i = int(z.argmax())
        return z.flat[i], F.flat[i] / max(N.flat[i], 1), i

    for s in SQUARES:
        k = max(3, int(round(s * diam)) | 1); F = _box(fi, k); z, rate, i = top(F, _box(wi, k), max(4, k * k * .4)); out += [z, rate]
        if s in WITH_RADIUS: iy, ix = divmod(i, F.shape[1]); out.append(np.hypot((iy - cy) / ay, (ix - cx) / ax))
    u, v = yy - cy, xx - cx
    for length in LINES:
        for width in WIDTHS:
            best = (-9, 0)
            for sn, cs in ANGLES:
                for shift in (0, .5):
                    a = np.floor((u * cs + v * sn) / (length * diam) + shift + 50).astype(int)
                    b = np.floor((v * cs - u * sn) / width + shift + 500).astype(int)
                    b -= b.min(); a -= a.min(); cell = a * (b.max() + 1) + b
                    best = max(best, top(np.bincount(cell, ff), np.bincount(cell), max(3, .5 * length * diam))[:2])
            out += list(best)
    ring = np.minimum((r * 6).astype(int), 5)
    out += list(np.bincount(ring, ff, 6) / np.maximum(np.bincount(ring, minlength=6), 1) / p)
    o = r > .85; t = ((np.arctan2(u[o], v[o]) + np.pi) / (2 * np.pi) * 16).astype(int) % 16
    d = np.bincount(t, ff[o], 16) / np.maximum(np.bincount(t, minlength=16), 1)
    return np.array(out + [d.max(), np.median(d), d.min(), (d > 2 * p).mean()], np.float32)
