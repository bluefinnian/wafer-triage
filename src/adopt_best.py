"""Make a trained CNN the shipped model and rebuild everything that depends on it, in order:
 1. models/final/model.pt  <- MODEL_PT
 2. reports/eval/evaluation.json, test outputs (temperature on validation lots, lot-bootstrap CIs on test lots)
 3. calibration.json: temperature, auto-accept threshold, test calibration (calibrate_final.py); the multi-label
    block is kept, the no_review block is rebuilt below
 4. novelty gate (build_novelty_gate.py)
 5. data/P_all.npy: calibrated probabilities for all 811,457 maps (score_all.py)
 6. no_review: CNN-only threshold for 1% validation misses, and the second-stage checker (checker_fit.py) with its
    threshold, sha256 and test / MixedWM38-test numbers
 7. sensitivity levels (sensitivity.py), NumPy twin (export_numpy.py, export_checker_numpy.py, check_numpy_twin.py)
 8. detectors and second check (train_detectors.py, fit_second_check.py; about 1 h)
 9. reports that read the shipped model: routing on test lots, checker on mixed defects, trend validation, demo history
Usage: python adopt_best.py ../models/supervised_sN/model.pt"""
import sys, os, json, shutil, subprocess, hashlib, pickle, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SRC = os.path.join(ROOT, "src"); FIN = os.path.join(ROOT, "models", "final")
mpt = os.path.abspath(sys.argv[1])
def run(*args):
    print(">>", " ".join(args), flush=True); subprocess.run([sys.executable, *args], cwd=SRC, check=True)

old = json.load(open(f"{FIN}/calibration.json"))
if not os.path.exists(f"{ROOT}/reports/eval_seed0"): shutil.copytree(f"{ROOT}/reports/eval", f"{ROOT}/reports/eval_seed0")   # seed-0 run, kept for the semi-supervised comparison
shutil.copy(mpt, f"{FIN}/model.pt")
run("evaluate.py", "../reports/eval", "supervised=../models/final/model.pt")
run("calibrate_final.py", "supervised", "../models/final/model.pt", "../reports/eval", "../models/final/calibration.json", "../reports/calibration.png")
cal = json.load(open(f"{FIN}/calibration.json")); cal["multilabel"] = old["multilabel"]; cal["no_review"] = {}
json.dump(cal, open(f"{FIN}/calibration.json", "w"), indent=1)
run("build_novelty_gate.py", "../models/final/model.pt", "../models/final/novelty_ref.npz", "../reports/novelty_gate.json")
run("score_all.py")

sys.path.insert(0, SRC)
from wt_data import WaferData, CLASSES
from wt_infer import resize32
from ml_data import build
import checker_fit, torch
from wt_model import Classifier
from wt_data import to_tensor
D = WaferData(); S = D.split(); va, te = S["validation"], S["test"]; yv, yt = D.y_all[va], D.y_all[te]
P = np.load(f"{ROOT}/data/P_all.npy"); z = np.load(f"{ROOT}/data/native/shape_feats.npz")
SF = np.full((len(P), z["F"].shape[1]), np.nan, np.float32); SF[z["row"]] = z["F"]
pv, pt = 1 - P[va, 0], 1 - P[te, 0]; t_cnn = checker_fit.threshold(pv, yv > 0)
def rates(d, called): return float((d & ~called).sum() / d.sum()), float((~d & called).sum() / (~d).sum())
m = Classifier(); m.load_state_dict(torch.load(f"{FIN}/model.pt", weights_only=True)); m.eval(); T = cal["temperature"]
def probs(X):
    with torch.no_grad(): return torch.softmax(m(to_tensor(np.stack([resize32(x) for x in X]))) / T, 1).numpy()
R = build(); MX = {}
for part in ("train", "validation", "test"):
    X, Y = R[f"mwm_{part}_X"], R[f"mwm_{part}_Y"]; cache = f"{ROOT}/data/mwm_{part}_feats_all.npz"
    if os.path.exists(cache): F = np.load(cache)["F"]
    else:
        from wt_shape import features; F = np.stack([features(x) for x in X]); np.savez(cache, F=F)
    MX[part] = (np.hstack([probs(X), F]), Y)
Xm = np.vstack([MX["train"][0], MX["validation"][0]]); dm = np.vstack([MX["train"][1], MX["validation"][1]]).sum(1) > 0
Xv, Xt = np.hstack([P[va], SF[va]]), np.hstack([P[te], SF[te]])
ck, oof = checker_fit.fit(Xv, yv > 0, D.lot[va], Xm, dm); t_ck = checker_fit.threshold(oof, yv > 0)
raw = pickle.dumps(ck); open(f"{FIN}/checker.pkl", "wb").write(raw)
st = ck.predict_proba(Xt)[:, 1] >= t_ck; XT, YT = MX["test"]; n = YT.sum(1); sm = ck.predict_proba(XT)[:, 1] >= t_ck
EL = CLASSES[1:].index("Edge-Loc"); single = n == 1
cm, cf = rates(yt > 0, pt >= t_cnn); km, kf = rates(yt > 0, st)
cal["no_review"] = {"defect_threshold": t_cnn, "target_val_miss_rate": 0.01, "val_miss_rate": float(((yv > 0) & (pv < t_cnn)).sum() / (yv > 0).sum()),
    "test_miss_rate": cm, "test_false_alarm_rate_on_good": cf,
    "checker": {"file": "checker.pkl", "sha256": hashlib.sha256(raw).hexdigest(), "threshold": t_ck,
                "features": "9 calibrated CNN probabilities + 21 full-resolution shape features (src/wt_shape.py)",
                "fitted_on": "WM-811K validation lots + MixedWM38 train/validation split (balanced weight); threshold from 5-fold out-of-fold scores over WM-811K validation lots for ~1% misses (src/checker_fit.py)",
                "test_miss_rate": km, "test_false_alarm_rate_on_good": kf,
                "test_misses_by_class": {CLASSES[k]: int(((yt == k) & ~st).sum()) for k in range(1, 9)},
                "mixedwm38_test_single_miss_rate": float((~sm[single]).mean()), "mixedwm38_test_any_defect_miss_rate": float((~sm[n > 0]).mean()),
                "mixedwm38_test_edge_loc_single_miss_rate": float((~sm[single & (YT[:, EL] == 1)]).mean()),
                "mixedwm38_test_normal_false_alarm_rate": float(sm[n == 0].mean()), "mixedwm38_test_normal_maps": int((n == 0).sum())}}
cal["model_source"] = os.path.relpath(mpt, ROOT)
json.dump(cal, open(f"{FIN}/calibration.json", "w"), indent=1); print(json.dumps(cal["no_review"], indent=1))
np.savez(f"{ROOT}/data/checker_oof.npz", oof=oof, dv=yv > 0, st=ck.predict_proba(Xt)[:, 1], dt=yt > 0)
run("sensitivity.py")
run("export_numpy.py", "../models/final"); run("export_checker_numpy.py", "../models/final"); run("check_numpy_twin.py")
# second check (fit_second_check.py): its detectors pick hard wafers with this CNN's scores, so retrain them first
for k in range(4): run("train_detectors.py", "--fold", str(k))
run("fit_second_check.py"); run("check_numpy_twin.py")
run("evaluate_routing.py", "../reports/routing_test.json")
run("checker_on_mixed.py")
run("eval_trends.py"); run("build_demo_history.py")
print("adopted", mpt)
