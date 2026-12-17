"""Automated second-stage check ("machine reviewer") for no-reviewer mode.
Inputs per map: CNN calibrated probabilities (9), full-resolution shape features (wt_shape, 21), and same-lot
context from the other wafers of the lot (CNN scores only; no labels). Gradient boosting decides defect vs none.
Fitting: the CNN's own training lots give over-confident CNN scores, so the checker is fitted on VALIDATION lots
(5-fold over lots for the threshold), then applied unchanged to TEST lots. Threshold: ~1% defect-miss rate."""
import json, os, sys, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from wt_data import WaferData, CLASSES
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = WaferData(); S = D.split(); P = np.load(f"{ROOT}/data/P_all.npy"); pd_all = 1 - P[:, 0]
z = np.load(f"{ROOT}/data/native/shape_feats.npz"); SF = np.full((len(P), z["F"].shape[1]), np.nan, np.float32); SF[z["row"]] = z["F"]
# lot context over ALL wafers of the lot (labelled or not), leaving the wafer itself out
lots, inv = np.unique(D.lot, return_inverse=True); n = np.bincount(inv)
s1 = np.bincount(inv, pd_all); s2 = np.bincount(inv, (pd_all >= 0.5).astype(float))
cls_hi = [np.bincount(inv, (P[:, k] >= 0.5).astype(float)) for k in range(1, 9)]
def lotfeat(rows):
    g = inv[rows]; m = np.maximum(n[g] - 1, 1)
    base = [(s1[g] - pd_all[rows]) / m, (s2[g] - (pd_all[rows] >= 0.5)) / m, n[g]]
    own = 1 + P[rows, 1:].argmax(1)   # share of lot-mates confidently showing the class this map leans to
    same = np.array([cls_hi[k - 1][gi] for k, gi in zip(own, g)]) - (P[rows, own] >= 0.5)
    return np.c_[np.array(base).T, same / m]
def X(rows, lot=True):
    parts = [P[rows], SF[rows]] + ([lotfeat(rows)] if lot else [])
    return np.hstack(parts)
def thr_for(y, s, target=0.01):
    sd = np.sort(s[y > 0]); k = int(np.floor(target * len(sd))); return float(sd[k])
def outcome(y, s, t, rows):
    pred_def = s >= t; miss = (y > 0) & ~pred_def; fa = (y == 0) & pred_def
    typ = 1 + P[rows, 1:].argmax(1); caught = (y > 0) & pred_def
    return {"miss_rate": float(miss.sum() / (y > 0).sum()), "misses": int(miss.sum()), "false_alarm_rate": float(fa.sum() / (y == 0).sum()),
            "false_alarms": int(fa.sum()), "false_alarms_per_day_5000": round(float(fa.mean()) * 5000),
            "type_right_when_caught": float((typ[caught] == y[caught]).mean()),
            "misses_by_class": {CLASSES[k]: int((miss & (y == k)).sum()) for k in range(1, 9) if (miss & (y == k)).any()}}
va, te = S["validation"], S["test"]; yv, yt = (D.y_all[va] > 0).astype(int), (D.y_all[te] > 0).astype(int)
res = {"cnn_only": {}}
tv = thr_for(D.y_all[va], pd_all[va]); res["cnn_only"] = {"threshold": tv, "test": outcome(D.y_all[te], pd_all[te], tv, te)}
models = {}
for lot in (False, True):
    name = "checker_with_lot_context" if lot else "checker_no_lot_context"
    Xv, Xt = X(va, lot), X(te, lot); oof = np.zeros(len(va))
    mk = lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, random_state=0)
    for tr, ho in GroupKFold(5).split(Xv, yv, D.lot[va]):
        oof[ho] = mk().fit(Xv[tr], yv[tr]).predict_proba(Xv[ho])[:, 1]
    t = thr_for(D.y_all[va], oof); clf = mk().fit(Xv, yv); st = clf.predict_proba(Xt)[:, 1]
    res[name] = {"threshold": t, "val_oof": outcome(D.y_all[va], oof, t, va), "test": outcome(D.y_all[te], st, t, te)}
    models[name] = clf
    np.save(f"{ROOT}/data/stage2_test_scores_{name}.npy", st)
json.dump(res, open(f"{ROOT}/reports/second_stage.json", "w"), indent=1)
import pickle; pickle.dump(models, open(f"{ROOT}/data/stage2_models.pkl", "wb"))
for k, v in res.items(): print(k, {a: v["test"][a] for a in ["miss_rate", "false_alarm_rate", "false_alarms_per_day_5000", "type_right_when_caught"]}, v["test"]["misses_by_class"])
