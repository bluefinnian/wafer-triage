"""NumPy-only twin of wt_shape.features (no scipy), plus a NumPy predictor for the exported second-stage checker.
Used by wt_infer_np in the in-browser demo; check_numpy_twin.py checks both against the originals.
Keep features() in step with wt_shape.py."""
import numpy as np
NAMES = ["fail_frac", "n_fail", "n_die", "n_comp", "comp_per_fail", "largest_frac_of_fails", "largest_frac_of_wafer",
         "second_frac_of_fails", "largest_elong", "largest_len_rel", "largest_fill", "largest_r", "longest_line_rel",
         "line_elong", "mean_r", "outer_share", "center_share", "sector_max_outer", "neigh2_share", "neigh2_excess",
         "big_comp_share"]


def _convolve8(a):
    """ndimage.convolve(a, ones((3,3)), mode="constant") for an int array."""
    p = np.pad(a, 1)
    H, W = a.shape
    return sum(p[i:i + H, j:j + W] for i in range(3) for j in range(3))


def _label8(f):
    """ndimage.label(f, structure=ones((3,3))): 8-connected components, numbered in raster order of first pixel."""
    H, W = f.shape
    lab = np.zeros((H, W), np.int32); n = 0
    for y0, x0 in zip(*np.nonzero(f)):
        if lab[y0, x0]: continue
        n += 1; lab[y0, x0] = n; stack = [(y0, x0)]
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < H and 0 <= xx < W and f[yy, xx] and not lab[yy, xx]:
                        lab[yy, xx] = n; stack.append((yy, xx))
    return lab, n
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
    nb = _convolve8(f.astype(int)) - f
    out["neigh2_share"] = (nb[f] >= 2).mean()
    dens = nf / nd; out["neigh2_excess"] = out["neigh2_share"] - (1 - (1 - dens) ** 8 - 8 * dens * (1 - dens) ** 7)
    lab, n = _label8(f); out["n_comp"] = n; out["comp_per_fail"] = n / nf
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


def explain(f):
    """Plain-language reasons from a features() vector, for the reviewer workspace."""
    v = dict(zip(NAMES, f)); out = []
    if v["n_fail"] == 0: return ["no failing dies"]
    if v["fail_frac"] >= 0.5: out.append("%.0f%% of dies fail" % (100 * v["fail_frac"]))
    if v["longest_line_rel"] >= 0.25 and v["line_elong"] >= 4:
        out.append("a line of failing dies across %.0f%% of the wafer diameter (scratch-like)" % (100 * v["longest_line_rel"]))
    if v["largest_frac_of_wafer"] >= 0.01:
        where = "centre" if v["largest_r"] < 0.3 else ("edge" if v["largest_r"] > 0.75 else "mid-radius")
        out.append("a cluster of %d failing dies near the %s" % (round(v["largest_frac_of_wafer"] * v["n_die"]), where))
    if v["second_frac_of_fails"] * v["n_fail"] >= max(8, 0.005 * v["n_die"]):
        out.append("a second cluster of %d failing dies" % round(v["second_frac_of_fails"] * v["n_fail"]))
    if v["sector_max_outer"] >= 0.35: out.append("edge failures bunched on one side (%.0f%% in one eighth of the rim)" % (100 * v["sector_max_outer"]))
    elif v["outer_share"] >= 0.6: out.append("failures spread all round the rim (ring-like)")
    if v["center_share"] >= 0.4: out.append("%.0f%% of failures in the centre" % (100 * v["center_share"]))
    if v["neigh2_excess"] >= 0.15: out.append("failing dies clump together more than chance would give")
    if not out: out.append("%d scattered failing dies (%.1f%%) with no clear shape" % (v["n_fail"], 100 * v["fail_frac"]))
    return out


class Checker:
    """predict_proba(X)[:, 1] of the exported HistGradientBoostingClassifier (binary, numeric splits)."""
    def __init__(self, path):
        z = np.load(path)
        self.z = {k: z[k] for k in z.files}

    def proba(self, X):
        return 1 / (1 + np.exp(-self.raw(X)))

    def raw(self, X):
        """Log-odds: decision_function(X) of the original."""
        z = self.z; X = np.asarray(X, np.float32).astype(np.float64)
        raw = np.full(len(X), float(z["baseline"]))
        for root in z["tree_root"]:
            node = np.full(len(X), root)
            leaf = z["is_leaf"][node]
            while not leaf.all():
                i = np.flatnonzero(~leaf); nd = node[i]
                x = X[i, z["feature"][nd]]
                go_left = np.where(np.isnan(x), z["missing_left"][nd], x <= z["threshold"][nd])
                node[i] = np.where(go_left, z["left"][nd], z["right"][nd])
                leaf = z["is_leaf"][node]
            raw += z["value"][node]
        return raw
