"""Which bins make up a wafer's failing pattern.

Failing dies are split into the pattern (connected groups of failing dies big enough to be a shape: at least 3 dies
and at least 10% of the failing dies) and scattered fails (everything else). For each bin, the share of pattern dies
and of scattered dies that carry it is reported. A pattern made mostly of one bin points at one failure mechanism
(for example a continuity bin along a scratch), which is what an engineer asks next.
For maps where the fails are not in connected groups (Random, Near-full) every failing die counts as pattern.
NumPy only (the Docker image has no SciPy)."""
import numpy as np


def _label8(f):
    """8-connected components of a boolean map: (labels, count)."""
    lab = np.zeros(f.shape, np.int32); n = 0; H, W = f.shape
    for y0, x0 in zip(*np.nonzero(f)):
        if lab[y0, x0]: continue
        n += 1; lab[y0, x0] = n; stack = [(y0, x0)]
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < H and 0 <= xx < W and f[yy, xx] and not lab[yy, xx]: lab[yy, xx] = n; stack.append((yy, xx))
    return lab, n


def pattern_mask(m):
    f = np.asarray(m) == 2; nf = int(f.sum())
    if nf == 0: return f
    lab, n = _label8(f)
    if n == 0: return f
    size = np.bincount(lab.ravel())[1:]; keep = np.flatnonzero((size >= 3) & (size >= 0.1 * nf)) + 1
    return np.isin(lab, keep) if keep.size else f


def pattern_bins(m, bins, name=str, top=5):
    """Rows of (bin, name, dies in pattern, share of pattern, dies scattered, share of scattered) and one sentence."""
    m = np.asarray(m); bins = np.asarray(bins); pm = pattern_mask(m); sc = (m == 2) & ~pm
    if not pm.any(): return {"rows": [], "sentence": ""}
    bp, bs = bins[pm], bins[sc]; u, c = np.unique(bp, return_counts=True); o = np.argsort(-c)
    rows = []
    for i in o[:top]:
        b = int(u[i]); ns = int((bs == b).sum())
        rows.append({"bin": b, "name": name(b), "in_pattern": int(c[i]), "share_of_pattern": float(c[i] / bp.size),
                     "scattered": ns, "share_of_scattered": float(ns / bs.size) if bs.size else None})
    r0 = rows[0]; label = ("bin %d (%s)" % (r0["bin"], r0["name"])) if r0["name"] else "bin %d" % r0["bin"]
    if r0["share_of_pattern"] >= 0.6:
        s = "The pattern is mostly %s: %d of its %d failing dies (%.0f%%)" % (label, r0["in_pattern"], bp.size, 100 * r0["share_of_pattern"])
        if r0["share_of_scattered"] is not None and bs.size >= 5:
            if r0["share_of_scattered"] >= 0.6: s += "; the scattered fails elsewhere are mostly that bin too, so it does not set the pattern apart."
            else: s += ", against %.0f%% of the scattered fails elsewhere." % (100 * r0["share_of_scattered"])
        else: s += "."
    else:
        s = "The pattern mixes bins: the most common is %s with %.0f%% of its %d failing dies." % (label, 100 * r0["share_of_pattern"], bp.size)
    return {"rows": rows, "sentence": s, "pattern_dies": int(bp.size), "scattered_dies": int(bs.size)}
