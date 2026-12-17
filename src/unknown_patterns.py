"""Find clusters of unlabelled maps that do not sit on any of the 8 known defect classes.

Version 2. Version 1 embedded maps with the self-supervised encoder; its clusters split by wafer outline
(product) and by "no failing dies at all", not by pattern (see reports/unknown_v1/). So here:
1. Wafers with < 1% failing dies are set aside (reported separately: they barely exist among labelled maps).
2. Descriptor: pattern_descriptor.describe (polar ring x angular-harmonic failure profile + density +
   clumping). Outline-free and rotation-invariant. Standardised.
3. Sample: 50,000 unlabelled + 15,000 labelled defect + 15,000 labelled "none" maps (all >= 1% failing).
   Labelled composition of each cluster is re-weighted to the true labelled class frequencies.
4. UMAP (n_neighbors=30, min_dist=0.0, 10-d, seed 0) -> HDBSCAN (min_cluster_size=200, min_samples=20).
   Same with seed 1 for stability (best Jaccard match). 2-d UMAP (min_dist=0.1) for the figure only.
5. Known-class test: a cluster sits on a known class if, after re-weighting, one defect class makes up
   >= 30% of its labelled members. Candidates: not on a known class, >= 200 maps, and either
   (a) mostly unlabelled-and-unlike-labelled (labelled members < 5% of the cluster) or
   (b) labelled members are mostly "none" but the cluster's clumping is above the 75th percentile of "none".
Usage: unknown_patterns.py SUPERVISED_PT OUTDIR"""
import sys, os, json
import numpy as np
import torch, torch.nn.functional as F
import umap
from sklearn.cluster import HDBSCAN
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from wt_data import WaferData, to_tensor, CLASSES
from wt_model import Classifier
from pattern_descriptor import describe

SUP, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True); torch.set_num_threads(4)
D = WaferData(); rng = np.random.default_rng(0)
frac = D.n_fail / np.maximum(D.n_die, 1); ok = frac >= 0.01
unl = np.flatnonzero((D.y_all < 0) & ok); dfc = np.flatnonzero((D.y_all > 0) & ok); non = np.flatnonzero((D.y_all == 0) & ok)
rows = np.sort(np.concatenate([rng.choice(unl, 50000, replace=False), rng.choice(dfc, 15000, replace=False), rng.choice(non, 15000, replace=False)]))
yv = D.y_all[rows]
# weights to undo the sampling of labelled maps
wcls = np.ones(9); wcls[0] = len(non) / 15000; wcls[1:] = len(dfc) / 15000
X = np.concatenate([describe(D.maps[rows[i:i + 5000]]) for i in range(0, len(rows), 5000)])
X = (X - X.mean(0)) / (X.std(0) + 1e-6)
sup = Classifier(); sup.load_state_dict(torch.load(SUP, weights_only=True)); sup.eval()
with torch.no_grad():
    P = torch.cat([F.softmax(sup(to_tensor(D.maps[rows[i:i + 4096]])), 1) for i in range(0, len(rows), 4096)]).numpy()
conf, spred = P.max(1), P.argmax(1); lift, dens = X[:, -1], frac[rows]
print("described", X.shape, flush=True)

def cluster(seed):
    Z = umap.UMAP(n_neighbors=30, min_dist=0.0, n_components=10, random_state=seed).fit_transform(X)
    return HDBSCAN(min_cluster_size=200, min_samples=20).fit_predict(Z)
lab0 = cluster(0); print("clusters", lab0.max() + 1, "noise", (lab0 < 0).mean(), flush=True)
lab1 = cluster(1); print("clusters seed1", lab1.max() + 1, "noise", (lab1 < 0).mean(), flush=True)
Z2 = umap.UMAP(n_neighbors=30, min_dist=0.1, n_components=2, random_state=0).fit_transform(X)

raw_lift = describe(D.maps[non[:20000]])[:, -1]; lift_ref = float(np.percentile(raw_lift, 75))
rawX_lift = np.concatenate([describe(D.maps[rows[i:i + 5000]])[:, -1] for i in range(0, len(rows), 5000)])
clusters = []
for c in range(lab0.max() + 1):
    mem = lab0 == c; lm = mem & (yv >= 0)
    comp = {CLASSES[k]: int((yv[lm] == k).sum()) for k in range(9)}
    wc = {CLASSES[k]: comp[CLASSES[k]] * wcls[k] for k in range(9)}; tot = sum(wc.values())
    dsh = {k: (v / tot if tot else 0.0) for k, v in wc.items() if k != "none"}
    top = max(dsh, key=dsh.get)
    j = max((np.sum(mem & (lab1 == c1)) / np.sum(mem | (lab1 == c1)) for c1 in range(lab1.max() + 1)), default=0)
    rec = {"cluster": c, "size": int(mem.sum()), "n_unlabelled": int((mem & (yv < 0)).sum()), "n_labelled": int(lm.sum()),
           "labelled_composition": comp, "top_defect_class": top, "top_defect_share_reweighted": float(dsh[top]),
           "none_share_reweighted": float(wc["none"] / tot) if tot else 0.0,
           "labelled_fraction": float(lm.mean() / mem.mean()) if mem.any() else 0.0,
           "mean_clumping": float(rawX_lift[mem].mean()), "mean_fail_fraction": float(dens[mem].mean()),
           "supervised_mean_conf": float(conf[mem].mean()),
           "supervised_pred_mix": {CLASSES[k]: int((spred[mem] == k).sum()) for k in range(9) if (spred[mem] == k).any()},
           "stability_jaccard_seed1": float(j)}
    rec["on_known_class"] = bool(rec["n_labelled"] >= 10 and rec["top_defect_share_reweighted"] >= 0.30)
    a = rec["n_labelled"] < 0.05 * rec["size"]
    b = rec["none_share_reweighted"] >= 0.5 and rec["mean_clumping"] > lift_ref
    rec["candidate"] = bool(not rec["on_known_class"] and rec["size"] >= 200 and (a or b))
    rec["why"] = "few labelled members" if a else ("labelled as none but clumped" if b else "")
    clusters.append(rec)
cands = sorted([c for c in clusters if c["candidate"]], key=lambda c: -c["size"])
clean = {"unlabelled_zero_failing": int(((D.y_all < 0) & (D.n_fail == 0)).sum()),
         "unlabelled_under_1pct": int(((D.y_all < 0) & ~ok).sum()), "labelled_under_1pct": int(((D.y_all >= 0) & ~ok).sum()),
         "unlabelled_total": int((D.y_all < 0).sum())}
summary = {"n_points": int(len(rows)), "n_clusters": int(lab0.max() + 1), "noise_fraction": float((lab0 < 0).mean()),
           "n_clusters_seed1": int(lab1.max() + 1), "noise_fraction_seed1": float((lab1 < 0).mean()),
           "clumping_p75_none": lift_ref, "clean_wafers": clean, "n_candidates": len(cands), "clusters": clusters}
json.dump(summary, open(os.path.join(OUT, "clusters.json"), "w"), indent=1)
np.savez(os.path.join(OUT, "embedding.npz"), rows=rows, y=yv, lab0=lab0, lab1=lab1, Z2=Z2, conf=conf, spred=spred)
print("candidates", len(cands), flush=True)
for c in clusters: print({k: c[k] for k in ["cluster", "size", "n_labelled", "top_defect_class", "top_defect_share_reweighted", "none_share_reweighted", "mean_clumping", "mean_fail_fraction", "supervised_mean_conf", "stability_jaccard_seed1", "candidate"]})

pal = ["#9e9e9e", "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6"]
fig, ax = plt.subplots(1, 2, figsize=(15, 7))
ax[0].scatter(*Z2[yv < 0].T, s=0.3, c="#e0e0e0", rasterized=True, label="unlabelled")
for k in range(9):
    mk = yv == k; ax[0].scatter(*Z2[mk].T, s=0.4, c=pal[k], rasterized=True, label=CLASSES[k])
ax[0].legend(markerscale=12, fontsize=8); ax[0].set_title("Failure-pattern embedding (UMAP 2-d), coloured by known label")
ax[1].scatter(*Z2.T, s=0.3, c="#e0e0e0", rasterized=True)
for c in cands:
    mk = lab0 == c["cluster"]; ax[1].scatter(*Z2[mk].T, s=0.6, rasterized=True)
    cx, cy = np.median(Z2[mk], 0); ax[1].text(cx, cy, "C%d" % c["cluster"], fontsize=11, weight="bold")
ax[1].set_title("Candidate new-pattern clusters (%d)" % len(cands))
for a_ in ax: a_.set_xticks([]); a_.set_yticks([])
fig.tight_layout(); fig.savefig(os.path.join(OUT, "umap_overview.png"), dpi=110); plt.close(fig)
cmap = ListedColormap(["#f2f2f2", "#7fa7d9", "#c0392b"])
for c in clusters:
    mem = np.flatnonzero((lab0 == c["cluster"]) & (yv < 0))
    if len(mem) < 16: mem = np.flatnonzero(lab0 == c["cluster"])
    pick = rng.choice(mem, min(16, len(mem)), replace=False)
    fig, ax = plt.subplots(2, 8, figsize=(13, 3.7))
    for a_, i in zip(ax.ravel(), pick):
        a_.imshow(D.maps[rows[i]], cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
    for a_ in ax.ravel(): a_.set_xticks([]); a_.set_yticks([])
    comp = ", ".join("%s %d" % (k, v) for k, v in c["labelled_composition"].items() if v)
    fig.suptitle("%sC%d: %d maps (%d unlabelled). Labelled members: %s" % ("CANDIDATE " if c["candidate"] else "", c["cluster"], c["size"], c["n_unlabelled"], comp or "none"), fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "cluster_C%02d.png" % c["cluster"]), dpi=95); plt.close(fig)
    np.save(os.path.join(OUT, "cluster_C%02d_rows.npy" % c["cluster"]), rows[lab0 == c["cluster"]])
