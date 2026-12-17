"""Full-resolution shape features of one wafer map (codes 0 off-wafer, 1 good, 2 fail), used by the second-stage check.
They describe where failing dies sit and whether they form lines (scratches) or clusters, at the map's own resolution:
the 32x32 resize can break a one-die-wide scratch."""
import numpy as np
from scipy import ndimage

NAMES = ["fail_frac", "n_fail", "n_die", "n_comp", "comp_per_fail", "largest_frac_of_fails", "largest_frac_of_wafer",
         "second_frac_of_fails", "largest_elong", "largest_len_rel", "largest_fill", "largest_r", "longest_line_rel",
         "line_elong", "mean_r", "outer_share", "center_share", "sector_max_outer", "neigh2_share", "neigh2_excess",
         "big_comp_share"]
K8 = np.ones((3, 3), int)


def features(m):
    m = np.asarray(m); w = m > 0; f = m == 2
    nd, nf = int(w.sum()), int(f.sum())
    out = dict.fromkeys(NAMES, 0.0); out["n_die"] = nd; out["n_fail"] = nf
    if nd == 0: return np.array([out[k] for k in NAMES], np.float32)
    out["fail_frac"] = nf / nd
    yy, xx = np.nonzero(w); cy, cx = yy.mean(), xx.mean(); R = max(np.sqrt(((yy - cy) ** 2 + (xx - cx) ** 2).max()), 1.0)
    if nf == 0: return np.array([out[k] for k in NAMES], np.float32)
    fy, fx = np.nonzero(f); r = np.sqrt((fy - cy) ** 2 + (fx - cx) ** 2) / R
    out["mean_r"] = r.mean(); out["outer_share"] = (r > 0.8).mean(); out["center_share"] = (r < 0.3).mean()
    o = r > 0.7
    if o.sum() >= 3:
        ang = np.arctan2(fy[o] - cy, fx[o] - cx); h = np.histogram(ang, bins=8, range=(-np.pi, np.pi))[0]
        out["sector_max_outer"] = h.max() / o.sum()
    nb = ndimage.convolve(f.astype(int), K8, mode="constant") - f
    out["neigh2_share"] = (nb[f] >= 2).mean()
    dens = nf / nd; out["neigh2_excess"] = out["neigh2_share"] - (1 - (1 - dens) ** 8 - 8 * dens * (1 - dens) ** 7)
    lab, n = ndimage.label(f, structure=K8); out["n_comp"] = n; out["comp_per_fail"] = n / nf
    sizes = np.bincount(lab.ravel())[1:]; order = np.argsort(-sizes)
    out["largest_frac_of_fails"] = sizes[order[0]] / nf; out["largest_frac_of_wafer"] = sizes[order[0]] / nd
    out["second_frac_of_fails"] = sizes[order[1]] / nf if n > 1 else 0.0
    out["big_comp_share"] = sizes[sizes >= max(5, 0.01 * nd)].sum() / nf
    def shape(ids):
        py, px = np.nonzero(np.isin(lab, ids))
        if len(py) < 3: return 1.0, len(py) / (2 * R), 1.0
        C = np.cov(np.vstack([py, px])); ev = np.sort(np.linalg.eigvalsh(C))[::-1]
        L = 4 * np.sqrt(max(ev[0], 1e-9)); el = np.sqrt(ev[0] / max(ev[1], 1e-3))
        return el, L / (2 * R), len(py) / max(L * 4 * np.sqrt(max(ev[1], 1e-9)), 1)
    lid = order[0] + 1; el, L, fill = shape([lid])
    out["largest_elong"], out["largest_len_rel"], out["largest_fill"] = min(el, 50), L, fill
    ly, lx = np.nonzero(lab == lid); out["largest_r"] = np.sqrt((ly.mean() - cy) ** 2 + (lx.mean() - cx) ** 2) / R
    # longest line: chain components of size >= 2 that are elongated; scratches are often broken into pieces
    best = (0.0, 1.0)
    for j in order[:6]:
        if sizes[j] < 2: break
        e, l, _ = shape([j + 1])
        if e > 3 and l > best[0]: best = (l, e)
    out["longest_line_rel"], out["line_elong"] = best[0], min(best[1], 50)
    return np.array([out[k] for k in NAMES], np.float32)
