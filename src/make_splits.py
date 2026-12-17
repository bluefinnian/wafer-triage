"""Lot-grouped train/validation/test split of the 172,950 labelled maps (9 classes).

StratifiedGroupKFold with 20 folds over lots: folds 0-13 train (~70%), 14-16 validation (~15%),
17-19 test (~15%). No lot appears in more than one split. Also writes one random (row-level,
class-stratified) split of the same proportions: the LEAKED split, kept only to show the leak.

Index files hold row numbers into labeled_index.npz (0..172949). Column `row` in that file maps
back to the row in the full 811,457-map arrays.
"""
import os, sys, json
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

IDX, OUT = sys.argv[1], sys.argv[2]
SEED = 20261217
os.makedirs(OUT, exist_ok=True)
z = np.load(IDX)
y, lot = z["label"], z["lot"]
n = len(y); rows = np.arange(n)
CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]

fold = np.full(n, -1)
for f, (_, te) in enumerate(StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED).split(rows, y, lot)):
    fold[te] = f
grouped = {"train": rows[fold <= 13], "validation": rows[(fold >= 14) & (fold <= 16)], "test": rows[fold >= 17]}

tr, rest = train_test_split(rows, test_size=0.30, stratify=y, random_state=SEED)
va, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=SEED)
leaked = {"train": np.sort(tr), "validation": np.sort(va), "test": np.sort(te)}

def save(splits, sub):
    d = os.path.join(OUT, sub); os.makedirs(d, exist_ok=True)
    for k, v in splits.items(): np.savetxt(os.path.join(d, k + ".txt"), v, fmt="%d")
save(grouped, "grouped_by_lot"); save(leaked, "LEAKED_random_rows")

def report(splits):
    out = {}
    for k, v in splits.items():
        c = {cl: int((y[v] == cl).sum()) for cl in CLASSES}
        out[k] = {"maps": int(len(v)), "lots": int(len(np.unique(lot[v]))), "share_of_maps": len(v) / n,
                  "class_counts": c, "class_share": {cl: c[cl] / len(v) for cl in CLASSES}}
    return out
rep = {"seed": SEED, "grouped_by_lot": report(grouped), "LEAKED_random_rows": report(leaked)}
# overlap checks
g = grouped
rep["grouped_lot_overlap"] = {a + "|" + b: int(len(np.intersect1d(lot[g[a]], lot[g[b]])))
                              for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]}
L = leaked
rep["leaked_test_maps_whose_lot_is_in_train"] = float(np.isin(lot[L["test"]], lot[L["train"]]).mean())
rep["leaked_test_lots_shared_with_train"] = int(len(np.intersect1d(lot[L["test"]], lot[L["train"]])))
json.dump(rep, open(os.path.join(OUT, "split_report.json"), "w"), indent=1)
print(json.dumps({k: rep[k] for k in ["grouped_lot_overlap", "leaked_test_maps_whose_lot_is_in_train", "leaked_test_lots_shared_with_train"]}))
for s in ["grouped_by_lot", "LEAKED_random_rows"]:
    for k in ["train", "validation", "test"]:
        r = rep[s][k]; print(s, k, r["maps"], r["lots"], " ".join("%s=%d" % (c, r["class_counts"][c]) for c in CLASSES))
