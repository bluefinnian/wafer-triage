"""Full-resolution look at novel clusters: renders and row-structure statistics from maps.bin."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wm import WM
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
d = WM("data"); cmap = ListedColormap(["#f2f2f2", "#7fa7d9", "#c0392b"]); rng = np.random.default_rng(11)
L = d.label != ""
def rowstats(m):
    wafer = m > 0; ys = np.flatnonzero(wafer.any(1))
    inside = np.arange(ys.min(), ys.max() + 1)
    empty_rows = int((~wafer[inside].any(1)).sum())
    nd = wafer.sum(1); nf = (m == 2).sum(1); r = nd > 0
    full_fail_rows = int(((nf[r] / nd[r]) >= 0.9).sum())
    return empty_rows, len(inside), full_fail_rows, int(r.sum())
out = {}
for k in [10, 0, 1, 2, 3, 4, 5, 6, 9]:
    rows = np.load("reports/novel/novel_N%02d_rows.npy" % k)
    h, w = d.height[rows], d.width[rows]
    hs, ws = np.bincount(h).argmax(), np.bincount(w).argmax()
    prod = np.flatnonzero((d.height == hs) & (d.width == ws))
    st_c = np.array([rowstats(d.map(i)) for i in rows])
    sp = rng.choice(prod, min(400, len(prod)), replace=False)
    st_p = np.array([rowstats(d.map(i)) for i in sp])
    nf_c = np.array([(d.map(i) == 2).mean() for i in rows[:300]])
    # identical-map check
    sig = [d.map(i).tobytes() for i in rows]
    out["N%d" % k] = {"maps": int(len(rows)), "grid": [int(hs), int(ws)], "product_maps": int(len(prod)), "product_labelled": int(L[prod].sum()),
        "cluster_mean_empty_rows_inside_wafer": float(st_c[:, 0].mean()), "cluster_rows_inside": float(st_c[:, 1].mean()),
        "product_mean_empty_rows_inside_wafer": float(st_p[:, 0].mean()), "product_share_maps_with_empty_rows": float((st_p[:, 0] > 0).mean()),
        "cluster_mean_rows_90pct_failing": float(st_c[:, 2].mean()), "cluster_rows_with_dies": float(st_c[:, 3].mean()),
        "product_mean_rows_90pct_failing": float(st_p[:, 2].mean()),
        "distinct_maps_in_cluster": len(set(sig))}
    pick = rng.choice(rows, 16, replace=False)
    fig, ax = plt.subplots(2, 8, figsize=(16, 4.6))
    for a, i in zip(ax.ravel(), pick):
        a.imshow(d.map(i), cmap=cmap, vmin=0, vmax=2, interpolation="nearest"); a.set_xticks([]); a.set_yticks([])
    fig.suptitle("N%d at native resolution (%dx%d): %d maps" % (k, hs, ws, len(rows)), fontsize=10)
    fig.tight_layout(); fig.savefig("reports/native/N%02d_native.png" % k, dpi=90); plt.close(fig)
    # whole product, random, not cluster: what does a typical map of this product look like?
    pp = rng.choice(prod, 8, replace=False)
    fig, ax = plt.subplots(1, 8, figsize=(16, 2.5))
    for a, i in zip(ax, pp):
        a.imshow(d.map(i), cmap=cmap, vmin=0, vmax=2, interpolation="nearest"); a.set_xticks([]); a.set_yticks([]); a.set_title(d.label[i] or "unlabelled", fontsize=7)
    fig.suptitle("Random maps of the same product %dx%d (not just the cluster)" % (hs, ws), fontsize=10)
    fig.tight_layout(); fig.savefig("reports/native/N%02d_product.png" % k, dpi=90); plt.close(fig)
json.dump(out, open("reports/native/native_check.json", "w"), indent=1)
print(json.dumps(out, indent=1))
