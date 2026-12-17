"""Supplementary leak probe: 1-nearest-neighbour on the same 10 standardised features, scored on
the grouped and the LEAKED random split. A memorising model shows how much lot overlap can inflate
a score. Not one of the requested baselines. Lot-cluster bootstrap as in baselines.py."""
import sys, os, json
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
FEAT, SPLITS, OUT = sys.argv[1:4]
z = np.load(FEAT); X = z["X"]; lot = z["lot"]
CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]
K = 9; y = np.array([CLASSES.index(s) for s in z["label"]]); rng = np.random.default_rng(1)
def mf1(C):
    tp = np.diag(C).astype(float); r = np.divide(tp, C.sum(1), out=np.zeros(K), where=C.sum(1) > 0)
    p = np.divide(tp, C.sum(0), out=np.zeros(K), where=C.sum(0) > 0)
    return np.divide(2*p*r, p+r, out=np.zeros(K), where=(p+r) > 0).mean()
out = {}
for sub in ["grouped_by_lot", "LEAKED_random_rows"]:
    tr = np.loadtxt(os.path.join(SPLITS, sub, "train.txt"), dtype=int); te = np.loadtxt(os.path.join(SPLITS, sub, "test.txt"), dtype=int)
    sc = StandardScaler().fit(X[tr]); p = KNeighborsClassifier(1, n_jobs=-1).fit(sc.transform(X[tr]), y[tr]).predict(sc.transform(X[te]))
    ul, inv = np.unique(lot[te], return_inverse=True); pl = np.zeros((len(ul), K*K), np.int64); np.add.at(pl, (inv, y[te]*K + p), 1)
    b = [mf1((rng.multinomial(len(ul), np.full(len(ul), 1/len(ul))) @ pl).reshape(K, K)) for _ in range(2000)]
    out[sub] = {"macro_f1": float(mf1(pl.sum(0).reshape(K, K))), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
    print(sub, out[sub])
json.dump(out, open(OUT, "w"), indent=1)
