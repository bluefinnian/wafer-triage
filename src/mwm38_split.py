"""MixedWM38 split with no leakage: exact duplicates and near-duplicates (4x4-block fail-density distance < 1.0, the
low tail well below the 1.6 median nearest-neighbour distance) are joined into groups (union-find over the 5 nearest
neighbours), and whole groups go to one side. StratifiedGroupKFold(20) by label combination, 70/15/15, seed 20261217."""
import json, os, numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); d = f"{ROOT}/data/mixedwm38"
z = np.load(f"{d}/mwm38.npz"); X, Y = z["X"], z["Y"]; N = len(X)
B = (X == 2).astype(np.float32).reshape(N, 13, 4, 13, 4).mean((2, 4)).reshape(N, -1)
dist, I = NearestNeighbors(n_neighbors=6).fit(B).kneighbors(B)
par = np.arange(N)
def f(a):
    while par[a] != a: par[a] = par[par[a]]; a = par[a]
    return a
for i in range(N):
    for dd, j in zip(dist[i, 1:], I[i, 1:]):
        if dd < 1.0: par[f(i)] = f(j)
g = np.array([f(i) for i in range(N)]); sizes = np.bincount(np.unique(g, return_inverse=True)[1])
combo = np.array([int("".join(map(str, y)), 2) for y in Y])
folds = list(StratifiedGroupKFold(20, shuffle=True, random_state=20261217).split(X, combo, g))
part = np.zeros(N, int)
for k, (_, ho) in enumerate(folds): part[ho] = 0 if k < 14 else (1 if k < 17 else 2)
split = {"train": np.flatnonzero(part == 0), "validation": np.flatnonzero(part == 1), "test": np.flatnonzero(part == 2)}
np.savez(f"{d}/split.npz", group=g, **split)
# leak check: nearest train map for every test map
dt, _ = NearestNeighbors(n_neighbors=1).fit(B[split["train"]]).kneighbors(B[split["test"]])
res = {"maps": N, "groups": int(len(sizes)), "maps_in_groups_of_2plus": int(sizes[sizes > 1].sum()), "largest_group": int(sizes.max()),
       "sizes": {k: int(len(v)) for k, v in split.items()},
       "test_maps_with_train_neighbour_closer_than_1.0": int((dt[:, 0] < 1.0).sum()),
       "label_counts": {k: Y[v].sum(0).tolist() for k, v in split.items()},
       "n_defects_per_map": {k: np.bincount(Y[v].sum(1), minlength=5).tolist() for k, v in split.items()}}
json.dump(res, open(f"{ROOT}/reports/mwm38_split.json", "w"), indent=1); print(json.dumps(res, indent=1))
