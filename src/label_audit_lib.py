"""Shared pieces of the label clean-up pass: loading the out-of-fold scores, the confident-learning flag rule, and
review sheets (pictures of flagged maps with their given and suggested labels)."""
import glob, os, json
import numpy as np
from wt_data import ROOT, CLASSES

A = f"{ROOT}/data/label_audit"


def load_wm_oof():
    """Out-of-fold softmax probabilities (172,950 x 9) in labelled order, from label_audit_oof.py (seed 0)."""
    meta = np.load(f"{ROOT}/data/wm/labelled32_meta.npz"); n = len(meta["label"]); L = np.full((n, 9), np.nan, np.float32)
    for f in sorted(glob.glob(f"{A}/oof_fold*_s0.npz")):
        z = np.load(f); L[z["pos"]] = z["logits"]
    assert not np.isnan(L).any(), "missing folds"
    P = np.exp(L - L.max(1, keepdims=True)); return P / P.sum(1, keepdims=True)


def load_mwm_oof():
    """Out-of-fold sigmoid probabilities (38,015 x 8), MixedWM38 label order, from label_audit_oof_mwm.py."""
    L = np.full((38015, 8), np.nan, np.float32)
    for f in sorted(glob.glob(f"{A}/mwm_oof_fold*_s0.npz")):
        z = np.load(f); L[z["pos"]] = z["logits"]
    assert not np.isnan(L).any(), "missing folds"
    return 1 / (1 + np.exp(-L))


def confident_flags(P, y):
    """Confident learning (Northcutt et al. 2021, 'confident joint'): per-class threshold t_j = mean P[:, j] over maps
    labelled j. A map is flagged when its own label's probability is below that label's threshold and the model's
    top class is another class whose probability clears that class's threshold. Returns (flag, suggested, t)."""
    k = P.shape[1]; t = np.array([P[y == j, j].mean() for j in range(k)])
    pred = P.argmax(1); flag = (pred != y) & (P[np.arange(len(y)), y] < t[y]) & (P[np.arange(len(y)), pred] >= t[pred])
    return flag, pred, t


def sheet(maps, titles, path, cols=10):
    """Grid of wafer maps (codes 0 off-wafer, 1 pass, 2 fail) with a title over each."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    rows = int(np.ceil(len(maps) / cols)); fig, ax = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.85))
    cm = ListedColormap(["#ffffff", "#9ecae1", "#d62728", "#000000"])
    for i, a in enumerate(np.atleast_1d(ax).ravel()):
        a.axis("off")
        if i < len(maps): a.imshow(maps[i], cmap=cm, vmin=0, vmax=3, interpolation="nearest"); a.set_title(titles[i], fontsize=6.5)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
