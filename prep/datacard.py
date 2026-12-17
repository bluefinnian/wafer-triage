"""Data card statistics for WM-811K. Full scan of every map (no prefix sampling).
Maps are read one at a time from the memmap; nothing is loaded into a dataframe."""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wm import WM, CLASSES

DATA, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
t = time.time()
d = WM(DATA)
n = d.n
# per-map die counts for every map (811k)
n_die = np.zeros(n, np.int32); n_fail = np.zeros(n, np.int32)
for i in range(n):
    c = np.bincount(d.map(i).ravel(), minlength=3)
    n_die[i] = c[1] + c[2]; n_fail[i] = c[2]
np.savez(os.path.join(DATA, "die_counts.npz"), n_die=n_die, n_fail=n_fail)
print("scan %.0fs" % (time.time() - t), flush=True)

L = d.label != ""
lab = d.label
card = {"n_maps": int(n), "n_labeled": int(L.sum()), "n_unlabeled": int((~L).sum())}

# classes
cc = {c: int((lab == c).sum()) for c in CLASSES}
card["class_counts"] = cc
card["class_share_of_labeled"] = {c: cc[c] / L.sum() for c in CLASSES}
card["imbalance_9class"] = {"most": "none", "least": min(cc, key=cc.get), "ratio": cc["none"] / min(cc.values())}
d8 = {c: v for c, v in cc.items() if c != "none"}
card["imbalance_8defect"] = {"most": max(d8, key=d8.get), "least": min(d8, key=d8.get), "ratio": max(d8.values()) / min(d8.values())}

# dimensions
def dims(mask):
    h, w = d.height[mask], d.width[mask]
    shapes, counts = np.unique(np.stack([h, w], 1), axis=0, return_counts=True)
    order = np.argsort(-counts)
    area = h * w
    q = lambda a: {k: float(v) for k, v in zip(["min", "p5", "p25", "median", "p75", "p95", "max"], np.percentile(a, [0, 5, 25, 50, 75, 95, 100]))}
    top = [{"h": int(shapes[j, 0]), "w": int(shapes[j, 1]), "n": int(counts[j])} for j in order[:15]]
    cum = np.cumsum(counts[order]) / counts.sum()
    return {"n_distinct_shapes": int(len(shapes)), "height": q(h), "width": q(w), "area_cells": q(area),
            "top15_shapes": top, "shapes_covering_50pct": int(np.searchsorted(cum, 0.5) + 1),
            "shapes_covering_90pct": int(np.searchsorted(cum, 0.9) + 1),
            "non_square_share": float((h != w).mean()),
            "die_count": q(n_die[mask])}
card["dims_all"] = dims(np.ones(n, bool)); card["dims_labeled"] = dims(L)
card["dims_by_class_median_area"] = {c: float(np.median(d.height[lab == c] * d.width[lab == c])) for c in CLASSES}

# lots
def lots(mask):
    u, cnt = np.unique(d.lot[mask], return_counts=True)
    bc = np.bincount(cnt)
    return {"n_lots": int(len(u)), "maps_per_lot": {"min": int(cnt.min()), "median": float(np.median(cnt)), "mean": float(cnt.mean()), "max": int(cnt.max())},
            "maps_per_lot_histogram": {str(k): int(v) for k, v in enumerate(bc) if v}}
card["lots_all"] = lots(np.ones(n, bool)); card["lots_labeled"] = lots(L)
# labeling pattern within lots
ul, inv = np.unique(d.lot, return_inverse=True)
lab_per_lot = np.bincount(inv, weights=L.astype(float)); tot_per_lot = np.bincount(inv)
has = lab_per_lot > 0
card["lots_label_coverage"] = {"lots_with_any_label": int(has.sum()),
    "lots_fully_labeled": int((lab_per_lot == tot_per_lot).sum()),
    "lots_partially_labeled": int((has & (lab_per_lot < tot_per_lot)).sum())}
# classes per labeled lot
li = np.flatnonzero(L)
pairs = np.unique(np.stack([inv[li], np.searchsorted(CLASSES, lab[li]) * 0 + np.array([CLASSES.index(x) for x in lab[li]])], 1), axis=0)
kpl = np.bincount(pairs[:, 0])[np.unique(pairs[:, 0])]
card["distinct_classes_per_labeled_lot"] = {str(k): int(v) for k, v in enumerate(np.bincount(kpl)) if v}
dl = np.unique(inv[li[lab[li] != "none"]])
card["lots_with_a_defect_label"] = int(len(dl))
# wafer index range
card["wafer_index"] = {"min": float(d.wafer_index.min()), "max": float(d.wafer_index.max())}
# die_size vs counted dies
card["die_size_matches_counted_dies_share"] = float((d.die_size == n_die).mean())

# empty / nearly empty, labeled
frac = np.where(n_die > 0, n_fail / np.maximum(n_die, 1), 0)
empty = {}
for c in CLASSES:
    m = lab == c
    empty[c] = {"n": int(m.sum()), "no_dies_at_all": int((n_die[m] == 0).sum()),
                "zero_failing_dies": int((n_fail[m] == 0).sum()),
                "le_5_failing_dies": int((n_fail[m] <= 5).sum()),
                "fail_frac_lt_1pct": int((frac[m] < 0.01).sum()),
                "median_fail_frac": float(np.median(frac[m]))}
card["empty_or_near_empty_labeled"] = empty
card["empty_definitions"] = {"zero_failing_dies": "no pixel equals 2", "le_5_failing_dies": "at most 5 pixels equal 2",
                             "fail_frac_lt_1pct": "failing dies / all dies < 0.01", "no_dies_at_all": "no pixel equals 1 or 2"}
card["unlabeled_fail_frac_median"] = float(np.median(frac[~L]))
card["pixel_codes"] = {"0": "outside wafer", "1": "good die", "2": "failing die"}
json.dump(card, open(os.path.join(OUT, "datacard.json"), "w"), indent=1)

# examples figure: 8 per class, fixed seed, drawn uniformly within class
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
rng = np.random.default_rng(811)
cmap = ListedColormap(["#f2f2f2", "#7fa7d9", "#c0392b"])
fig, axes = plt.subplots(len(CLASSES), 8, figsize=(12, 13.5))
picked = {}
for r, c in enumerate(CLASSES):
    idx = rng.choice(np.flatnonzero(lab == c), 8, replace=False); picked[c] = idx.tolist()
    for k, i in enumerate(idx):
        ax = axes[r, k]; ax.imshow(d.map(i), cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("%dx%d, %d fail" % (d.height[i], d.width[i], n_fail[i]), fontsize=7)
        if k == 0: ax.set_ylabel("%s\n(n=%d)" % (c, cc[c]), fontsize=10)
fig.suptitle("WM-811K: 8 random labelled maps per class (seed 811). Blue = good die, red = failing die", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.98))
fig.savefig(os.path.join(OUT, "examples_per_class.png"), dpi=110)
json.dump({k: v for k, v in picked.items()}, open(os.path.join(OUT, "examples_rows.json"), "w"))

# dims figure
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].hist(d.height, bins=100, color="#4a6fa5"); ax[0].set_title("Map height (rows), all 811,457"); ax[0].set_yscale("log")
ax[1].hist(d.width, bins=100, color="#4a6fa5"); ax[1].set_title("Map width (cols), all 811,457"); ax[1].set_yscale("log")
ax[2].hist(n_die, bins=100, color="#4a6fa5"); ax[2].set_title("Dies per wafer, all maps"); ax[2].set_yscale("log")
for a in ax: a.set_ylabel("maps (log)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "dimensions.png"), dpi=110)
print("done %.0fs" % (time.time() - t))
