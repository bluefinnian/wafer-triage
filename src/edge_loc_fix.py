"""Edge-Loc is the type the no-reviewer checker misses most on MixedWM38. Does showing the checker MixedWM38
training wafers fix that, without hurting WM-811K?
Variants (all: gradient boosting on 9 calibrated CNN probabilities + 21 full-resolution shape features):
  A  shipped recipe: fitted on WM-811K validation lots only
  B  A plus MixedWM38 train+validation split wafers (every map without value 3; target = any defect)
  C  B with MixedWM38 rows down-weighted so they count as much as the WM-811K rows in total
Threshold: always from 5-fold out-of-fold scores on WM-811K validation lots for 1% misses (MixedWM38 rows stay
in every training fold). Scored on WM-811K test lots and the MixedWM38 TEST split only.
Usage: python edge_loc_fix.py MODEL_PT [TEMPERATURE]  -> reports/edge_loc_fix.json"""
import sys, os, json, numpy as np, torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from wt_data import WaferData, to_tensor, CLASSES
from wt_model import Classifier
from wt_infer import resize32
from wt_shape import features
from ml_data import build
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); torch.set_num_threads(int(os.environ.get("NTHREADS", 4)))
mpt = sys.argv[1]; T = float(sys.argv[2]) if len(sys.argv) > 2 else json.load(open(f"{ROOT}/models/final/calibration.json"))["temperature"]
D = WaferData(); S = D.split(); va, te = S["validation"], S["test"]; yv, yt = D.y_all[va], D.y_all[te]
z = np.load(f"{ROOT}/data/native/shape_feats.npz"); SF = np.full((len(D.y_all), z["F"].shape[1]), np.nan, np.float32); SF[z["row"]] = z["F"]
R = build()
m = Classifier(); m.load_state_dict(torch.load(mpt, weights_only=True)); m.eval()
def probs(X32, bs=4096):
    with torch.no_grad(): return torch.cat([torch.softmax(m(to_tensor(X32[i:i + bs])) / T, 1) for i in range(0, len(X32), bs)]).numpy()
def mwm(part):
    X, Y = R[f"mwm_{part}_X"], R[f"mwm_{part}_Y"]; cache = f"{ROOT}/data/mwm_{part}_feats_all.npz"
    if os.path.exists(cache): F = np.load(cache)["F"]
    else: F = np.stack([features(x) for x in X]); np.savez(cache, F=F)
    return np.hstack([probs(np.stack([resize32(x) for x in X])), F]), Y
Xtr_m = []; Ytr_m = []
for p in ("train", "validation"):
    a, b = mwm(p); Xtr_m.append(a); Ytr_m.append(b)
Xtr_m = np.vstack(Xtr_m); ytr_m = np.vstack(Ytr_m).sum(1) > 0
Xte_m, Yte_m = mwm("test"); nte = Yte_m.sum(1)
Xv, Xt = np.hstack([probs(D.maps[va]), SF[va]]), np.hstack([probs(D.maps[te]), SF[te]])
mk = lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, random_state=0)
EL = CLASSES[1:].index("Edge-Loc")
def evaluate(ck, t):
    st = ck.predict_proba(Xt)[:, 1] >= t; sm = ck.predict_proba(Xte_m)[:, 1] >= t; d = yt > 0
    single = nte == 1
    return {"threshold": t, "wm_test_miss": float((d & ~st).sum() / d.sum()), "wm_test_false_alarm": float((~d & st).sum() / (~d).sum()),
            "wm_test_misses_by_class": {CLASSES[k]: int(((yt == k) & ~st).sum()) for k in range(1, 9)},
            "mwm_test_single_miss": float((~sm[single]).mean()), "mwm_test_any_miss": float((~sm[nte > 0]).mean()),
            "mwm_test_normal_false_alarm": float(sm[nte == 0].mean()), "mwm_test_normal_n": int((nte == 0).sum()),
            "mwm_test_edge_loc_single_miss": float((~sm[single & (Yte_m[:, EL] == 1)]).mean()),
            "mwm_test_edge_loc_any_miss": float((~sm[Yte_m[:, EL] == 1]).mean()),
            "mwm_test_single_miss_by_class": {c: round(float((~sm[single & (Yte_m[:, j] == 1)]).mean()), 4) for j, c in enumerate(CLASSES[1:])}}
res = {}; models = {}
for name, use_m, wm_ in [("A_wm_validation_only", False, None), ("B_plus_mixedwm38", True, 1.0), ("C_plus_mixedwm38_balanced", True, len(va) / len(Xtr_m))]:
    def fit(rows):
        X, y, w = Xv[rows], yv[rows] > 0, np.ones(len(rows))
        if use_m: X, y, w = np.vstack([X, Xtr_m]), np.r_[y, ytr_m], np.r_[w, np.full(len(Xtr_m), wm_)]
        return mk().fit(X, y, sample_weight=w)
    oof = np.zeros(len(va))
    for tr, ho in GroupKFold(5).split(Xv, yv > 0, D.lot[va]): oof[ho] = fit(tr).predict_proba(Xv[ho])[:, 1]
    sd = np.sort(oof[yv > 0]); t = float(sd[int(np.floor(0.01 * len(sd)))]); ck = fit(np.arange(len(va)))
    res[name] = evaluate(ck, t); models[name] = ck
    print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[name].items() if not isinstance(v, dict)}, flush=True)
json.dump(res, open(f"{ROOT}/reports/edge_loc_fix.json", "w"), indent=1)
import pickle; pickle.dump(models, open(f"{ROOT}/data/edge_loc_checkers.pkl", "wb"))
