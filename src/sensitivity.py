"""Sensitivity levels for per-product settings: the second-stage checker's threshold for a chosen defect-miss rate.
Same procedure as second_stage.py (no lot context): out-of-fold checker scores on VALIDATION lots give the
threshold for each target miss rate; the shipped checker is then scored on TEST lots to report what each level
gives. Writes models/final/sensitivity.json (read by product_config.py)."""
import json, os, pickle, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from wt_data import WaferData
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = WaferData(); S = D.split(); P = np.load(f"{ROOT}/data/P_all.npy")
z = np.load(f"{ROOT}/data/native/shape_feats.npz"); SF = np.full((len(P), z["F"].shape[1]), np.nan, np.float32); SF[z["row"]] = z["F"]
va, te = S["validation"], S["test"]; yv, yt = D.y_all[va] > 0, D.y_all[te] > 0
Xv, Xt = np.hstack([P[va], SF[va]]), np.hstack([P[te], SF[te]]); oof = np.zeros(len(va))
mk = lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, random_state=0)
for tr, ho in GroupKFold(5).split(Xv, yv, D.lot[va]): oof[ho] = mk().fit(Xv[tr], yv[tr]).predict_proba(Xv[ho])[:, 1]
c = json.load(open(f"{ROOT}/models/final/calibration.json")); ck = pickle.load(open(f"{ROOT}/models/final/checker.pkl", "rb"))
st = ck.predict_proba(Xt)[:, 1]; sd = np.sort(oof[yv])
levels = {}
for name, target in [("strict", 0.005), ("default", 0.01), ("relaxed", 0.02), ("lenient", 0.05)]:
    t = c["no_review"]["checker"]["threshold"] if name == "default" else float(sd[int(np.floor(target * len(sd)))])
    levels[name] = {"target_miss_rate": target, "checker_threshold": t, "test_miss_rate": round(float((yt & (st < t)).sum() / yt.sum()), 4),
                    "test_false_alarm_rate": round(float((~yt & (st >= t)).sum() / (~yt).sum()), 4)}
out = {"about": "Second-stage checker thresholds by target defect-miss rate, set on WM-811K validation lots; test_* are WM-811K test lots.", "levels": levels}
json.dump(out, open(f"{ROOT}/models/final/sensitivity.json", "w"), indent=1); print(json.dumps(levels, indent=1))
