"""Shared metrics for the process-sensor models (binary: 1 = fail / abnormal)."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

SEED = 20261218


def far_at_recall(y, p, recall=0.9):
    """False-alarm rate (share of good units flagged) needed to catch `recall` of bad units."""
    pos = np.sort(p[y == 1])[::-1]
    k = int(np.ceil(recall * len(pos)))
    thr = pos[k - 1]
    return float((p[y == 0] >= thr).mean())


def recall_at_far(y, p, far=0.05):
    """Share of bad units caught when `far` of good units are flagged.

    Like every metric here, a unit counts as flagged when its score is >= the threshold.
    """
    thr = np.quantile(p[y == 0], 1 - far)
    return float((p[y == 1] >= thr).mean())


def ber(y, pred):
    """Balanced error rate, as in the UCI SECOM baselines."""
    return float(0.5 * ((pred[y == 1] == 0).mean() + (pred[y == 0] == 1).mean()))


def best_ba_threshold(y, p):
    """Threshold that maximises balanced accuracy on (y, p); used on training data only."""
    best, thr = -1, 0.5
    for t in np.unique(p):
        ba = 1 - ber(y, (p >= t).astype(int))
        if ba > best:
            best, thr = ba, t
    return thr


def summarise(y, p, pred, n_boot=1000):
    """Point metrics + 95% bootstrap intervals (resampling units)."""
    def m(yy, pp, dd):
        return dict(roc_auc=roc_auc_score(yy, pp), pr_auc=average_precision_score(yy, pp),
                    ber=ber(yy, dd), recall_at_5pct_far=recall_at_far(yy, pp, 0.05),
                    far_at_90pct_recall=far_at_recall(yy, pp, 0.9))
    point = m(y, p, pred)
    rng = np.random.default_rng(SEED)
    boots = {k: [] for k in point}
    n = len(y)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].sum() < 2 or y[i].sum() == n:
            continue
        for k, v in m(y[i], p[i], pred[i]).items():
            boots[k].append(v)
    return {k: dict(value=round(float(v), 4),
                    ci95=[round(float(np.percentile(boots[k], 2.5)), 4),
                          round(float(np.percentile(boots[k], 97.5)), 4)])
            for k, v in point.items()} | dict(n=int(n), n_bad=int(y.sum()),
                                                prevalence=round(float(y.mean()), 4))
