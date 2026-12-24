"""Second check for no-reviewer mode: takes the wafers the first check (checker.pkl) finds suspicious and throws out
false alarms. No new data; every wafer below was already in the project.

  first score < gate       -> not a defect (the second check does not run)
  otherwise                -> second score = gradient boosting on 9 detector probabilities + 21 shape features
                              (wt_shape.py) + 34 scan statistics (wt_scan.py), averaged in log-odds over the 4 detectors
  second score >= threshold -> defect

Why it beats the first check: the first check could only learn from validation lots (3,829 defects). Four detectors, each
blind to a quarter of the training lots (train_detectors.py), give fair scores for the training lots too, so this one
learns from 21,690 defects.

Fitted on: training lots (each wafer scored by the detector that never saw its lot) + validation lots + MixedWM38
train/validation maps, weighted to count as much as the validation lots. Cleaned labels for fitting; the ORIGINAL
labels for every threshold and every reported number. Gate and thresholds come from validation lots only (5-fold
out-of-fold by lot, 2 shuffles). Test lots are only reported on.

Usage: python fit_second_check.py     (after train_detectors.py for folds 0..3; about 3 min)
Writes models/final/checker2.pkl, calibration.json (no_review.second_check), sensitivity.json, NumPy copies,
reports/second_check.json, data/second_check_scores.npz (final score of all labelled wafers, for the trend scripts)."""
import hashlib, json, multiprocessing as mp, os, pickle
import numpy as np, torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
import checker_fit, export_checker_numpy, export_numpy
from clean_labels import load_clean_wm
from ml_data import build
from train_detectors import FOLDS, probs
from wt_data import WaferData, to_tensor, CLASSES, ROOT
from wt_infer import resize32
from wt_model import Classifier
from wt_scan import scan
from wt_shape import features

FIN, DATA = f"{ROOT}/models/final", f"{ROOT}/data"
PARAMS = dict(max_iter=700, learning_rate=.03, max_leaf_nodes=31, max_features=.3, min_samples_leaf=60, l2_regularization=1.0, random_state=0)
LEVELS = [("strict", .005), ("default", .01), ("relaxed", .02), ("lenient", .05)]
GATE_MISS = .001     # share of validation defects the first check may drop before the second check sees them
sig = lambda x: 1 / (1 + np.exp(-x))


def job(a): return JOB(a)


def pmap(fn, items, chunk=200):
    global JOB; JOB = fn
    with mp.get_context("fork").Pool(4) as p: return p.map(job, items, chunksize=chunk)


def cached(name, make):
    f = f"{DATA}/detectors/{name}.npy"
    if not os.path.exists(f): np.save(f, make())
    return np.load(f)


def main():
    torch.set_num_threads(4); D = WaferData(); S = D.split(); tr, va, te = S["train"], S["validation"], S["test"]; R = build()
    cal = json.load(open(f"{FIN}/calibration.json")); P = np.load(f"{DATA}/P_all.npy", mmap_mode="r")
    z = np.load(f"{DATA}/native/shape_feats.npz"); at = {k: np.searchsorted(z["row"], S[k]) for k in S}; SF = {k: z["F"][at[k]] for k in S}
    ix = np.load(f"{DATA}/native/labeled_index_nolot.npz"); B = np.memmap(f"{DATA}/native/labeled_maps.bin", dtype=np.uint8, mode="r")
    O, H, W = ix["offset"], ix["height"], ix["width"]
    G = cached("scan_labelled", lambda: np.stack(pmap(lambda i: scan(np.asarray(B[O[i]:O[i] + H[i] * W[i]]).reshape(H[i], W[i])), range(len(O)))))
    mwm = {}
    for p in ("train", "validation", "test"):
        X = R[f"mwm_{p}_X"]; mwm[p] = (cached(f"shape_mwm_{p}", lambda: np.stack(pmap(features, X))), cached(f"scan_mwm_{p}", lambda: np.stack(pmap(scan, X))))
    dets = []
    for k in range(FOLDS):
        m = Classifier(9); m.load_state_dict(torch.load(f"{FIN}/detector_{k}.pt", weights_only=True)); dets.append(m)
    fold = [np.load(f"{DATA}/detectors/fold_{k}.npz") for k in range(FOLDS)]
    y = {k: D.y_all[S[k]] for k in S}; dv = y["validation"] > 0; clean, keep = load_clean_wm()
    c = {k: clean[at[k]] > 0 for k in S}; ok = {k: keep[at[k]] for k in S}

    # rows: training lots with held-out detector scores; validation lots and MixedWM38 with one detector drawn per wafer
    rng = np.random.default_rng(5); Dt = np.zeros((len(tr), 9), np.float32)
    for f in fold: Dt[f["pos"]] = f["D"]
    fresh = np.ones(len(R["mwm_train_X"]), bool); fresh[fold[0]["mwm_used"]] = False     # maps the detectors trained on are left out
    mF = np.r_[mwm["train"][0][fresh], mwm["validation"][0]]; mG = np.r_[mwm["train"][1][fresh], mwm["validation"][1]]
    dm = np.r_[R["mwm_train_Y"][fresh], R["mwm_validation_Y"]].sum(1) > 0
    pick = lambda A: np.stack(A)[rng.integers(FOLDS, size=len(A[0])), np.arange(len(A[0]))]
    Xt = np.hstack([Dt, SF["train"], G[at["train"]]]); Xv = np.hstack([pick([f["val"] for f in fold]), SF["validation"], G[at["validation"]]])
    Xm = np.hstack([pick([np.r_[f["mwm_tr"][fresh], f["mwm_va"]] for f in fold]), mF, mG])

    def fit(rows):
        r = rows[ok["validation"][rows]]; X = np.vstack([Xt[ok["train"]], Xv[r], Xm]); d = np.r_[c["train"][ok["train"]], c["validation"][r], dm]
        w = np.r_[np.ones(len(X) - len(Xm)), np.full(len(Xm), len(va) / len(Xm))]
        return HistGradientBoostingClassifier(**PARAMS).fit(X, d, sample_weight=w)
    def raw(m, det_probs, F, g): return sum(m.decision_function(np.hstack([q, F, g])) for q in det_probs) / FOLDS

    # gate and thresholds, validation lots only
    m1 = Classifier(9); m1.load_state_dict(torch.load(f"{FIN}/model.pt", weights_only=True)); T = cal["temperature"]
    def shipped(X):
        m1.eval(); X = np.stack([resize32(x) for x in X])
        with torch.no_grad(): return torch.cat([torch.softmax(m1(to_tensor(X[i:i + 4096])) / T, 1) for i in range(0, len(X), 4096)]).numpy()
    X1m = np.vstack([np.hstack([shipped(R[f"mwm_{p}_X"]), mwm[p][0]]) for p in ("train", "validation")])
    d1m = np.r_[R["mwm_train_Y"], R["mwm_validation_Y"]].sum(1) > 0
    _, s1v = checker_fit.fit(np.hstack([P[va], SF["validation"]]), dv, D.lot[va], X1m, d1m); gate = checker_fit.threshold(s1v, dv, GATE_MISS)
    jobs = [(r, a, b) for r in range(2) for a, b in GroupKFold(5, shuffle=True, random_state=10 + r).split(Xv, dv, D.lot[va])]
    oof = np.zeros((2, len(va)))
    for r, a, ho in jobs: oof[r, ho] = raw(fit(a), [f["val"][ho] for f in fold], SF["validation"][ho], G[at["validation"]][ho])   # one at a time: forking after a fit can hang
    oof[:, s1v < gate] = -30.
    thr = {n: float(sig(np.mean([checker_fit.threshold(o, dv, q) for o in oof]))) for n, q in LEVELS}

    # final fit, saved with its hash
    ck2 = fit(np.arange(len(va))); blob = pickle.dumps(ck2); open(f"{FIN}/checker2.pkl", "wb").write(blob)
    ck1 = pickle.load(open(f"{FIN}/checker.pkl", "rb")); assert hashlib.sha256(open(f"{FIN}/checker.pkl", "rb").read()).hexdigest() == cal["no_review"]["checker"]["sha256"]
    def final(p1, det_probs, F, g):
        s1 = ck1.predict_proba(np.hstack([p1, F]))[:, 1]; return np.where(s1 >= gate, sig(raw(ck2, det_probs, F, g)), 0.), s1
    st, s1t = final(P[te], [probs(m, R["wm_test_X"]) for m in dets], SF["test"], G[at["test"]]); dt = y["test"] > 0
    n = R["mwm_test_Y"].sum(1); sm, _ = final(shipped(R["mwm_test_X"]), [probs(m, R["mwm_test_X"]) for m in dets], *mwm["test"])

    # report: the first check alone against both checks, per sensitivity level, with 95% intervals over test lots
    old = {"default": cal["no_review"]["checker"]["threshold"], **{k: checker_fit.threshold(s1v, dv, q) for k, q in LEVELS if k != "default"}}
    lots, inv = np.unique(D.lot[te], return_inverse=True); b = np.random.default_rng(1); boot = [np.bincount(b.integers(len(lots), size=len(lots)), minlength=len(lots)) for _ in range(2000)]
    rep = {"gate": gate, "good_wafers_reaching_second_check_test": float((s1t[~dt] >= gate).mean()), "levels": {}}
    per = lambda v: np.bincount(inv, v.astype(float)); nd, ng = per(dt), per(~dt)
    for name, q in LEVELS:
        a, e = s1t >= old[name], st >= thr[name]; ci = lambda v, m: [round(float(x), 4) for x in np.quantile([(k * per(v)).sum() / (k * m).sum() for k in boot], [.025, .975])]
        num = lambda v: {"missed": int((dt & ~v).sum()), "miss_rate": float((~v[dt]).mean()), "miss_ci95": ci(dt & ~v, nd), "false_alarms": int((~dt & v).sum()),
                         "false_alarm_rate": float(v[~dt].mean()), "false_alarm_ci95": ci(~dt & v, ng)}
        rep["levels"][name] = {"target_miss_rate": q, "first_check_only": dict(num(a), threshold=old[name]), "both_checks": dict(num(e), threshold=thr[name]),
                               "val_out_of_fold_false_alarm_rate": float(np.mean([(sig(o[~dv]) >= thr[name]).mean() for o in oof])),
                               "val_out_of_fold_false_alarm_rate_first_check": float((s1v[~dv] >= old[name]).mean())}
    e = st >= thr["default"]; a = s1t >= old["default"]
    rep["test_defects"], rep["test_good"] = int(dt.sum()), int((~dt).sum())
    rep["test_misses_by_class"] = {CLASSES[k]: {"first_check_only": int((~a[y["test"] == k]).sum()), "both_checks": int((~e[y["test"] == k]).sum())} for k in range(1, 9)}
    cl = clean[at["test"]]; kp = keep[at["test"]]
    rep["on_cleaned_test_labels"] = {k: {"miss_rate": float((~v[kp & (cl > 0)]).mean()), "false_alarm_rate": float(v[kp & (cl == 0)].mean())} for k, v in (("first_check_only", a), ("both_checks", e))}
    rep["mixedwm38_test"] = {"defects_missed": float((sm[n > 0] < thr["default"]).mean()), "normal_flagged": float((sm[n == 0] >= thr["default"]).mean()), "normal_maps": int((n == 0).sum())}
    json.dump(rep, open(f"{ROOT}/reports/second_check.json", "w"), indent=1)

    d = rep["levels"]["default"]["both_checks"]
    cal["no_review"]["second_check"] = {"file": "checker2.pkl", "sha256": hashlib.sha256(blob).hexdigest(), "detectors": [f"detector_{k}.pt" for k in range(FOLDS)],
        "gate": gate, "threshold": thr["default"], "features": "9 detector probabilities + 21 shape features (wt_shape.py) + 34 scan statistics (wt_scan.py), averaged over the detectors",
        "fitted_on": "WM-811K training lots (held-out detector scores) + validation lots + MixedWM38 train/validation; gate and threshold from validation lots",
        "test_miss_rate": d["miss_rate"], "test_false_alarm_rate_on_good": d["false_alarm_rate"],
        "mixedwm38_test_any_defect_miss_rate": rep["mixedwm38_test"]["defects_missed"], "mixedwm38_test_normal_false_alarm_rate": rep["mixedwm38_test"]["normal_flagged"],
        "report": "reports/second_check.json"}
    json.dump(cal, open(f"{FIN}/calibration.json", "w"), indent=1)
    json.dump({"about": "Thresholds on the no-reviewer defect score (second check, fit_second_check.py) by target defect-miss rate, set on WM-811K validation lots; test_* are WM-811K test lots.",
               "levels": {k: {"target_miss_rate": q, "checker_threshold": thr[k], "test_miss_rate": round(rep["levels"][k]["both_checks"]["miss_rate"], 4),
                              "test_false_alarm_rate": round(rep["levels"][k]["both_checks"]["false_alarm_rate"], 4)} for k, q in LEVELS}}, open(f"{FIN}/sensitivity.json", "w"), indent=1)
    export_numpy.main_dir(FIN); export_checker_numpy.main(FIN)

    # final score of every labelled wafer (training lots with the detector that did not see them), for the trend scripts
    allraw = np.zeros(len(D.labeled_rows)); allraw[at["test"]] = st
    s1 = ck1.predict_proba(np.hstack([P[D.labeled_rows], z["F"]]))[:, 1]
    allraw[at["train"]] = sig(ck2.decision_function(Xt)); allraw[at["validation"]] = sig(raw(ck2, [f["val"] for f in fold], SF["validation"], G[at["validation"]]))
    np.savez(f"{DATA}/second_check_scores.npz", row=D.labeled_rows, score=np.where(s1 >= gate, allraw, 0.))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__": main()
