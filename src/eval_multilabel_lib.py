"""Metric helpers shared by the multi-label evaluations (same definitions as eval_multilabel.py)."""
import numpy as np


def best_thr(Y, P):
    """Per-label threshold with the best F1 on (Y, P), from 37 values in 0.05..0.95; 0.5 when a label never occurs."""
    t = np.full(Y.shape[1], 0.5)
    for j in range(Y.shape[1]):
        if Y[:, j].sum() == 0: continue
        cand = np.linspace(0.05, 0.95, 37); f = [2 * (Y[:, j] & (P[:, j] >= c)).sum() / max(Y[:, j].sum() + (P[:, j] >= c).sum(), 1) for c in cand]
        t[j] = cand[int(np.argmax(f))]
    return t


def label_f1(Y, B):
    tp = (Y & B).sum(0); return 2 * tp / np.maximum(Y.sum(0) + B.sum(0), 1)


def macro9(y, p):
    C = np.bincount(y * 9 + p, minlength=81).reshape(9, 9); tp = np.diag(C).astype(float)
    r = tp / np.maximum(C.sum(1), 1); pr = tp / np.maximum(C.sum(0), 1)
    return float(np.mean(np.where(r + pr > 0, 2 * r * pr / np.maximum(r + pr, 1e-12), 0)))
