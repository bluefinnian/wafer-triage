"""SECOM pass/fail models. Run datacard.py first.

Usage: python process/secom/train.py <secom_dir> <out_dir>

Honest evaluation: rolling-origin time split (TimeSeriesSplit, 5 folds): each fold trains on all
units before its test block. SECOM has no lot or tool ids, so time order is the only grouping.
Leaked baseline: shuffled, stratified 5-fold CV (units from the same days sit in train and test),
which is also how the UCI baselines were run (10-fold CV).

Preprocessing is fitted on each training fold only: drop columns >50% missing or constant,
median-impute, standardise. Decision threshold for BER is chosen on the training fold
(inner 3-fold out-of-fold predictions, max balanced accuracy).
"""
import json, sys
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parents[1]))
from load import load
from common import SEED, best_ba_threshold, summarise


class DropSparse(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        miss = np.isnan(X).mean(0)
        with np.errstate(all="ignore"):
            sd = np.nanstd(X, 0)
        sd = np.nan_to_num(sd)
        self.keep_ = (miss <= 0.5) & (sd > 0)
        return self

    def transform(self, X):
        return X[:, self.keep_]


MODELS = {
    "logistic_l2": make_pipeline(DropSparse(), SimpleImputer(strategy="median"), StandardScaler(),
                                 LogisticRegression(C=0.01, class_weight="balanced", max_iter=5000)),
    "gradient_boosting": make_pipeline(DropSparse(), HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=200, class_weight="balanced",
        l2_regularization=1.0, random_state=SEED)),
}


def run(model, X, y, splits):
    p = np.full(len(y), np.nan); pred = np.full(len(y), -1)
    for tr, te in splits:
        inner = cross_val_predict(clone(model), X[tr], y[tr], method="predict_proba",
                                  cv=StratifiedKFold(3, shuffle=True, random_state=SEED))[:, 1]
        thr = best_ba_threshold(y[tr], inner)
        m = clone(model).fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
        pred[te] = (p[te] >= thr).astype(int)
    ok = ~np.isnan(p)
    return p, pred, ok


def main():
    X, y, t = load(sys.argv[1])
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    idx = np.arange(len(y))
    schemes = {
        "time_ordered": list(TimeSeriesSplit(n_splits=5).split(idx)),
        "LEAKED_shuffled": list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(idx, y)),
    }
    res = {"note": __doc__.strip().splitlines()[0], "schemes": {}}
    for sname, splits in schemes.items():
        te_all = np.concatenate([te for _, te in splits])
        res["schemes"][sname] = {"test_units": int(len(te_all)), "test_fails": int(y[te_all].sum()),
                                 "models": {}}
        for mname, model in MODELS.items():
            p, pred, ok = run(model, X, y, splits)
            res["schemes"][sname]["models"][mname] = summarise(y[ok], p[ok], pred[ok])
            print(sname, mname, {k: v["value"] for k, v in res["schemes"][sname]["models"][mname].items()
                                 if isinstance(v, dict)}, flush=True)
            if sname == "time_ordered":
                np.savez(out / f"oof_{mname}.npz", p=p, pred=pred, y=y)
    # per-fold drift view for the time split (logistic)
    folds = []
    for k, (tr, te) in enumerate(schemes["time_ordered"]):
        folds.append(dict(fold=k, train_units=int(len(tr)), test_from=str(t[te[0]])[:10],
                          test_to=str(t[te[-1]])[:10], test_fails=int(y[te].sum()),
                          train_fail_rate=round(float(y[tr].mean()), 3)))
    res["time_folds"] = folds
    # stable features: fit logistic on all data, top |coef|
    lr = clone(MODELS["logistic_l2"]).fit(X, y)
    cols = np.flatnonzero(lr[0].keep_)
    coef = lr[-1].coef_[0]
    top = np.argsort(-np.abs(coef))[:15]
    res["top_features_logistic_all_data"] = [dict(column=int(cols[i]), coef=round(float(coef[i]), 4))
                                             for i in top]
    res["uci_baselines_ber_10fold_random"] = {"best (Ftest, 40 features)": 0.335,
                                              "worst (Relief)": 0.401}
    (out / "results.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
