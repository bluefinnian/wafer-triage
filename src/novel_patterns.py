"""Step 3, method actually used for the candidates: novelty relative to the labelled data, then clustering.

Why: density clustering of all maps (unknown_patterns.py, kept for the record) returns one large mixed
cluster plus small clusters of near-clean wafers; no cluster stands apart from the known classes there.
So we ask a sharper question: which unlabelled maps are unlike EVERY labelled map?

1. Representation: penultimate layer (64-d) of the supervised CNN, averaged over 4 rotations, standardised.
   It is the space in which known classes are separable (test macro-F1 0.82).
2. Novelty = mean Euclidean distance to the 10 nearest labelled TRAINING maps (all 9 classes, incl. "none").
3. Threshold = 99th percentile of the same score for labelled VALIDATION maps (other lots). So ~1% of
   known-pattern maps exceed it by construction; unlabelled maps above it are "unlike anything labelled".
4. Pool: 150,000 unlabelled maps with >= 1% failing dies (random, seed 0). Wafers with < 1% failing dies
   are a separate finding (they are essentially absent from the labelled set).
5. Novel maps -> UMAP (n_neighbors=15, min_dist=0.0, 5-d, seed 0) -> HDBSCAN(min_cluster_size=40, min_samples=10);
   stability = best Jaccard match against a seed-1 refit. 16 maps rendered per cluster.
Usage: novel_patterns.py SUPERVISED_PT OUTDIR"""
import sys, os, json
import numpy as np
import torch, torch.nn.functional as F
import umap
from sklearn.cluster import HDBSCAN
from sklearn.neighbors import NearestNeighbors
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from wt_data import WaferData, to_tensor, CLASSES
from wt_model import Classifier

SUP, OUT = sys.argv[1:3]; os.makedirs(OUT, exist_ok=True); torch.set_num_threads(4)
D = WaferData(); S = D.split(); rng = np.random.default_rng(0)
m = Classifier(); m.load_state_dict(torch.load(SUP, weights_only=True)); m.eval()
def emb(rows):
    E, P = [], []
    with torch.no_grad():
        for i in range(0, len(rows), 4096):
            x = to_tensor(D.maps[rows[i:i + 4096]])
            E.append(sum(m.embed(torch.rot90(x, k, (2, 3))) for k in range(4)) / 4); P.append(F.softmax(m(x), 1))
    return torch.cat(E).numpy(), torch.cat(P).numpy()
frac = D.n_fail / np.maximum(D.n_die, 1)
pool = rng.choice(np.flatnonzero((D.y_all < 0) & (frac >= 0.01)), 150000, replace=False); pool.sort()
Etr, _ = emb(S["train"]); Eva, _ = emb(S["validation"]); Eun, Pun = emb(pool)
mu, sd = Etr.mean(0), Etr.std(0) + 1e-6
Etr, Eva, Eun = (Etr - mu) / sd, (Eva - mu) / sd, (Eun - mu) / sd
nn_ = NearestNeighbors(n_neighbors=10).fit(Etr)
nov_va = nn_.kneighbors(Eva)[0].mean(1); nov_un = nn_.kneighbors(Eun)[0].mean(1)
thr = float(np.percentile(nov_va, 99))
novel = nov_un > thr
print("threshold", thr, "novel unlabelled", novel.sum(), "of", len(pool), flush=True)
nidx = np.flatnonzero(novel); En = Eun[nidx]
def clus(seed):
    Z = umap.UMAP(n_neighbors=15, min_dist=0.0, n_components=5, random_state=seed).fit_transform(En)
    return HDBSCAN(min_cluster_size=40, min_samples=10).fit_predict(Z)
l0, l1 = clus(0), clus(1)
Z2 = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=0).fit_transform(En)
ytr = D.y_all[S["train"]]
res = {"pool": int(len(pool)), "threshold_p99_validation": thr, "n_novel": int(novel.sum()), "novel_share": float(novel.mean()),
       "validation_share_above": float((nov_va > thr).mean()), "n_clusters": int(l0.max() + 1), "noise_share": float((l0 < 0).mean()),
       "n_clusters_seed1": int(l1.max() + 1), "clusters": []}
cmap = ListedColormap(["#f2f2f2", "#7fa7d9", "#c0392b"])
for c in range(l0.max() + 1):
    mem = nidx[l0 == c]; rows = pool[mem]
    nnlab = ytr[nn_.kneighbors(Eun[mem], n_neighbors=10)[1]]
    nncomp = {CLASSES[k]: float((nnlab == k).mean()) for k in range(9)}
    sp = Pun[mem]
    j = max((np.sum((l0 == c) & (l1 == c1)) / np.sum((l0 == c) | (l1 == c1)) for c1 in range(l1.max() + 1)), default=0.0)
    rec = {"cluster": c, "size": int(len(mem)), "novelty_mean": float(nov_un[mem].mean()), "fail_fraction_mean": float(frac[rows].mean()),
           "nearest_labelled_class_mix": nncomp, "supervised_pred_mix": {CLASSES[k]: int((sp.argmax(1) == k).sum()) for k in range(9) if (sp.argmax(1) == k).any()},
           "supervised_mean_conf": float(sp.max(1).mean()), "stability_jaccard_seed1": float(j),
           "n_lots": int(len(np.unique(D.lot[rows])))}
    res["clusters"].append(rec)
    pick = rng.choice(rows, min(16, len(rows)), replace=False)
    fig, ax = plt.subplots(2, 8, figsize=(13, 3.8))
    for a_, r in zip(ax.ravel(), pick): a_.imshow(D.maps[r], cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
    for a_ in ax.ravel(): a_.set_xticks([]); a_.set_yticks([])
    top = sorted(nncomp.items(), key=lambda kv: -kv[1])[:2]
    fig.suptitle("Novel cluster N%d: %d maps from %d lots. Nearest labelled maps: %s. Stability %.2f" %
                 (c, len(mem), rec["n_lots"], ", ".join("%s %.0f%%" % (k, 100 * v) for k, v in top), j), fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "novel_N%02d.png" % c), dpi=95); plt.close(fig)
    np.save(os.path.join(OUT, "novel_N%02d_rows.npy" % c), rows)
    print({k: v for k, v in rec.items() if k not in ("grid_shapes_top3",)}, flush=True)
json.dump(res, open(os.path.join(OUT, "novel_clusters.json"), "w"), indent=1)
np.savez(os.path.join(OUT, "novel_embedding.npz"), rows=pool[nidx], Z2=Z2, l0=l0, l1=l1, nov=nov_un[nidx])
fig, ax = plt.subplots(figsize=(7, 6)); ax.scatter(*Z2[l0 < 0].T, s=2, c="#cccccc")
for c in range(l0.max() + 1):
    mk = l0 == c; ax.scatter(*Z2[mk].T, s=3); cx, cy = np.median(Z2[mk], 0); ax.text(cx, cy, "N%d" % c, fontsize=10, weight="bold")
ax.set_xticks([]); ax.set_yticks([]); ax.set_title("Unlabelled maps unlike any labelled map (%d of %d), clustered" % (novel.sum(), len(pool)), fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "novel_overview.png"), dpi=110)
