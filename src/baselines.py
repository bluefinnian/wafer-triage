"""Step 4 baselines on the lot-grouped split, plus the same logistic regression on the LEAKED random split.

- Majority class: always predict the most common training label.
- Logistic regression: multinomial, 10 features (features.py), StandardScaler fit on train only,
  class_weight='balanced', C chosen on validation macro-F1 from a fixed grid. Test touched once.
- 95% CIs: percentile bootstrap, 2,000 resamples of test LOTS (cluster bootstrap), because maps
  in a lot are correlated. The same lot bootstrap is used for the leaked split for comparability.
"""
import sys, json, os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

FEAT, SPLITS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]
K = len(CLASSES)
z = np.load(FEAT); X = z["X"]; lot = z["lot"]
y = np.array([CLASSES.index(s) for s in z["label"]])
rng = np.random.default_rng(20261217)
B = 2000

def load(sub): return {k: np.loadtxt(os.path.join(SPLITS, sub, k + ".txt"), dtype=int) for k in ["train", "validation", "test"]}

def conf(t, p):
    return np.bincount(t * K + p, minlength=K * K).reshape(K, K)

def metrics(C):
    tp = np.diag(C).astype(float); sup = C.sum(1); pr = C.sum(0)
    rec = np.divide(tp, sup, out=np.zeros(K), where=sup > 0)
    prec = np.divide(tp, pr, out=np.zeros(K), where=pr > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)
    return {"macro_f1": f1.mean(), "balanced_accuracy": rec.mean(), "accuracy": tp.sum() / C.sum(),
            **{"recall_" + c: rec[j] for j, c in enumerate(CLASSES)}, **{"f1_" + c: f1[j] for j, c in enumerate(CLASSES)}}

def evaluate(idx, pred):
    t = y[idx]; ul, inv = np.unique(lot[idx], return_inverse=True)
    per_lot = np.zeros((len(ul), K * K), np.int64)
    np.add.at(per_lot, (inv, t * K + pred), 1)
    point = metrics(per_lot.sum(0).reshape(K, K))
    boots = {k: [] for k in point}
    for _ in range(B):
        w = rng.multinomial(len(ul), np.full(len(ul), 1 / len(ul)))
        m = metrics((w @ per_lot).reshape(K, K))
        for k in m: boots[k].append(m[k])
    return {k: {"value": float(point[k]), "ci95": [float(np.percentile(boots[k], 2.5)), float(np.percentile(boots[k], 97.5))]} for k in point}, \
           {"n_maps": int(len(idx)), "n_lots": int(len(ul))}

GRID = [0.001, 0.01, 0.1, 1, 10, 100]
def fit_lr(s):
    best = None
    for c in GRID:
        mdl = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=3000))
        mdl.fit(X[s["train"]], y[s["train"]])
        mf1 = metrics(conf(y[s["validation"]], mdl.predict(X[s["validation"]])))["macro_f1"]
        if best is None or mf1 > best[0]: best = (mf1, c, mdl)
    return best

res = {"classes": CLASSES, "bootstrap": "percentile, %d resamples of test lots" % B}
g = load("grouped_by_lot")
maj = np.bincount(y[g["train"]]).argmax()
res["majority_class"] = {"predicts": CLASSES[maj], "split": "grouped_by_lot test"}
res["majority_class"]["metrics"], res["majority_class"]["test_size"] = evaluate(g["test"], np.full(len(g["test"]), maj))

vf1, c, mdl = fit_lr(g)
res["logreg_grouped"] = {"C": c, "val_macro_f1": vf1, "split": "grouped_by_lot test"}
pg = mdl.predict(X[g["test"]])
res["logreg_grouped"]["metrics"], res["logreg_grouped"]["test_size"] = evaluate(g["test"], pg)
res["logreg_grouped"]["confusion_test"] = conf(y[g["test"]], pg).tolist()
lr = mdl[-1]
res["logreg_grouped"]["coef_standardised"] = {CLASSES[k]: dict(zip(z["names"].tolist(), lr.coef_[k].round(3).tolist())) for k in range(K)}

l = load("LEAKED_random_rows")
vf1, c, mdl = fit_lr(l)
res["LEAKED_logreg_random_split"] = {"C": c, "val_macro_f1": vf1, "split": "LEAKED_random_rows test (lots shared with train)"}
res["LEAKED_logreg_random_split"]["metrics"], res["LEAKED_logreg_random_split"]["test_size"] = evaluate(l["test"], mdl.predict(X[l["test"]]))
json.dump(res, open(OUT, "w"), indent=1)
for k in ["majority_class", "logreg_grouped", "LEAKED_logreg_random_split"]:
    m = res[k]["metrics"]
    print(k, res[k].get("C", ""), " ".join("%s=%.3f[%.3f,%.3f]" % (q, m[q]["value"], *m[q]["ci95"]) for q in ["macro_f1", "balanced_accuracy", "accuracy"]))
