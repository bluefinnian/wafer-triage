"""Fitting recipe of the shipped second-stage checker (no-reviewer mode), shared by adopt_best.py and sensitivity.py.
Gradient boosting on 9 calibrated CNN probabilities + 21 full-resolution shape features (wt_shape.py), target =
any defect. Training rows: WM-811K VALIDATION lots (not the CNN's training lots, whose CNN scores are over-confident)
plus every MixedWM38 train/validation-split wafer without the value 3, down-weighted so the two sources weigh the
same in total (edge_loc_fix.py, variant C: cuts Edge-Loc misses on MixedWM38 test with WM-811K unchanged).
Thresholds come from 5-fold out-of-fold scores over WM-811K validation lots (MixedWM38 rows stay in every fold)."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

PARAMS = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, random_state=0)


def fit(Xv, dv, lots, Xm=None, dm=None, folds=5):
    """Xv, dv: WM-811K validation features and is-defect; lots: their lot ids; Xm, dm: MixedWM38 rows.
    Returns (classifier fitted on all rows, out-of-fold scores on the WM-811K rows)."""
    wm = len(Xv) / len(Xm) if Xm is not None and len(Xm) else None
    def one(rows):
        X, y, w = Xv[rows], dv[rows], np.ones(len(rows))
        if wm: X, y, w = np.vstack([X, Xm]), np.r_[y, dm], np.r_[w, np.full(len(Xm), wm)]
        return HistGradientBoostingClassifier(**PARAMS).fit(X, y, sample_weight=w)
    oof = np.zeros(len(Xv))
    for tr, ho in GroupKFold(folds).split(Xv, dv, lots): oof[ho] = one(tr).predict_proba(Xv[ho])[:, 1]
    return one(np.arange(len(Xv))), oof


def threshold(oof, dv, target=0.01):
    s = np.sort(oof[dv]); return float(s[int(np.floor(target * len(s)))])
