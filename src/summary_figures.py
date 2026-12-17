"""Figures for the two-page summary: confusion matrix and the new-cluster panel."""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wt_data import WaferData, CLASSES
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports")
E = json.load(open(os.path.join(R, "eval", "evaluation.json")))["supervised"]
C = np.array(E["confusion"]); Cn = C / C.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(6.4, 5.4))
ax.imshow(Cn, cmap="Blues", vmin=0, vmax=1)
for i in range(9):
    for j in range(9):
        if C[i, j]: ax.text(j, i, "%d" % C[i, j], ha="center", va="center", fontsize=7, color="white" if Cn[i, j] > 0.5 else "#333")
ax.set_xticks(range(9)); ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(9)); ax.set_yticklabels(["%s (%d)" % (c, C[k].sum()) for k, c in enumerate(CLASSES)], fontsize=8)
ax.set_xlabel("predicted"); ax.set_ylabel("true (test maps)")
ax.set_title("CNN, lot-grouped test split: counts, colour = row share (recall)", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(R, "confusion_matrix.png"), dpi=150); plt.close(fig)

D = WaferData(); rng = np.random.default_rng(3); cmap = ListedColormap(["#f2f2f2", "#7fa7d9", "#c0392b"])
meta = np.load(os.path.join(R, "..", "data", "all_meta.npz")); h, w = meta["height"], meta["width"]
nc = json.load(open(os.path.join(R, "novel", "novel_clusters.json")))["clusters"]
show = [(10, "N10: row stripes on a labelled product (40x40). Model says Random, 1.00"),
        (0, "N0: product 58x52, never labelled. Model says Edge-Ring, 1.00"),
        (3, "N3: product 55x51, never labelled. Model says Edge-Ring, 0.99"),
        (5, "N5: product 68x64, never labelled. near-identical maps across lots. Model says Edge-Ring, 1.00"),
        (4, "N4: product 68x65, never labelled. Model says Edge-Ring, 0.99")]
fig, ax = plt.subplots(len(show), 8, figsize=(10, 7.2))
for r, (k, title) in enumerate(show):
    rows = np.load(os.path.join(R, "novel", "novel_N%02d_rows.npy" % k)); pick = rng.choice(rows, 8, replace=False)
    for c, i in enumerate(pick):
        ax[r, c].imshow(D.maps[i], cmap=cmap, vmin=0, vmax=2, interpolation="nearest"); ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
    rec = nc[k]
    ax[r, 0].set_title("%s  [%d maps, %d lots, stability %.2f]" % (title, rec["size"], rec["n_lots"], rec["stability_jaccard_seed1"]), fontsize=7.5, loc="left")
fig.suptitle("Unlabelled maps unlike any labelled map: 5 of 14 clusters (8 of the 16 rendered maps each)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(R, "new_clusters.png"), dpi=140); plt.close(fig)
print("ok")
