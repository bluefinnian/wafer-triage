"""Normal/abnormal models for the raw Olszewski wafer etch-sensor data. Run datacard.py first.

Usage: python process/wafer/train.py <wafer_dir> <out_dir>

Honest evaluation: StratifiedGroupKFold (5 folds) grouped by run, so no run (batch) is in both
train and test. Leaked baseline: shuffled stratified 5-fold over wafers. Out-of-fold predictions
are pooled over the 5 test folds. Threshold for BER is chosen on each training fold (inner
3-fold out-of-fold predictions, grouped the same way as the outer split).

Features per sensor: the series resampled to 32 points plus mean, std, min, max, first, last
(6 x 38 = 228) and the series length. A length-only model checks for a shortcut.
"""
import collections, json, sys
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parents[1]))
from load import load
from common import SEED, best_ba_threshold, summarise

N_POINTS = 32


def features(W):
    rows = []
    for r in W:
        f = []
        for s in r["series"]:
            grid = np.linspace(0, len(s) - 1, N_POINTS)
            f += list(np.interp(grid, np.arange(len(s)), s))
            f += [s.mean(), s.std(), s.min(), s.max(), s[0], s[-1]]
        f.append(len(r["series"][0]))
        rows.append(f)
    return np.asarray(rows, dtype=np.float64)


MODELS = {
    "length_only_logistic": ("len", make_pipeline(StandardScaler(), LogisticRegression(
        class_weight="balanced"))),
    "logistic_l2": ("all", make_pipeline(StandardScaler(), LogisticRegression(
        C=0.1, class_weight="balanced", max_iter=5000))),
    "gradient_boosting": ("all", HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=300, class_weight="balanced",
        l2_regularization=1.0, random_state=SEED)),
}


def run(model, X, y, groups, outer, inner_cv):
    p = np.zeros(len(y)); pred = np.zeros(len(y), int)
    for tr, te in outer:
        inner = np.zeros(len(tr))
        for itr, ite in inner_cv(X[tr], y[tr], groups[tr]):
            inner[ite] = clone(model).fit(X[tr][itr], y[tr][itr]).predict_proba(X[tr][ite])[:, 1]
        thr = best_ba_threshold(y[tr], inner)
        p[te] = clone(model).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        pred[te] = (p[te] >= thr).astype(int)
    return p, pred


def main():
    W = load(sys.argv[1])
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    y = np.array([r["y"] for r in W]); runs = np.array([r["run"] for r in W])
    faults = np.array([r["fault"] for r in W])
    Xall = features(W); Xlen = Xall[:, -1:]
    sgk = lambda k: StratifiedGroupKFold(k, shuffle=True, random_state=SEED)
    skf = lambda k: StratifiedKFold(k, shuffle=True, random_state=SEED)
    schemes = {
        "grouped_by_run": (list(sgk(5).split(Xall, y, runs)),
                           lambda X, yy, g: sgk(3).split(X, yy, g)),
        "LEAKED_shuffled": (list(skf(5).split(Xall, y)),
                            lambda X, yy, g: skf(3).split(X, yy)),
    }
    res = {"note": __doc__.strip().splitlines()[0], "schemes": {}}
    for sname, (outer, inner_cv) in schemes.items():
        res["schemes"][sname] = {"models": {}}
        for mname, (fs, model) in MODELS.items():
            X = Xlen if fs == "len" else Xall
            p, pred = run(model, X, y, runs, outer, inner_cv)
            s = summarise(y, p, pred)
            if mname == "gradient_boosting":
                s["recall_by_fault_at_chosen_threshold"] = {
                    f: f"{int(pred[(faults == f)].sum())}/{int((faults == f).sum())}"
                    for f, _ in collections.Counter(faults[y == 1]).most_common()}
                s["normal_flagged_at_chosen_threshold"] = f"{int(pred[y == 0].sum())}/{int((y == 0).sum())}"
                if sname == "grouped_by_run":
                    np.savez(out / "oof_gradient_boosting.npz", p=p, pred=pred, y=y, run=runs)
            res["schemes"][sname]["models"][mname] = s
            print(sname, mname, {k: v["value"] for k, v in s.items() if isinstance(v, dict)
                                 and "value" in v}, flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
