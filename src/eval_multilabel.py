"""Evaluate multi-label models on held-out maps of both datasets.
Per-label thresholds are chosen on validation (max F1 per label, on the datasets the model was trained on), then
applied to test. MixedWM38: per-label F1, exact-match accuracy by number of overlapping defects, named pairs.
WM-811K: maps collapse to one class (no label over threshold -> none, else the top label) for 9-class macro-F1,
compared with the single-label CNN (0.820). CIs: bootstrap over maps (MixedWM38, no lots) / lots (WM-811K)."""
import json, os, sys, numpy as np
from ml_data import build, LABELS
from wt_data import WaferData, CLASSES
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = build(); rng = np.random.default_rng(0)
def sig(x): return 1 / (1 + np.exp(-x))
def best_thr(Y, P):
    t = np.full(8, 0.5)
    for j in range(8):
        if Y[:, j].sum() == 0: continue
        cand = np.linspace(0.05, 0.95, 37); f = [2 * (Y[:, j] & (P[:, j] >= c)).sum() / max(Y[:, j].sum() + (P[:, j] >= c).sum(), 1) for c in cand]
        t[j] = cand[int(np.argmax(f))]
    return t
def label_f1(Y, B): tp = (Y & B).sum(0); return 2 * tp / np.maximum(Y.sum(0) + B.sum(0), 1)
def macro9(y, p):
    C = np.bincount(y * 9 + p, minlength=81).reshape(9, 9); tp = np.diag(C).astype(float)
    r = tp / np.maximum(C.sum(1), 1); pr = tp / np.maximum(C.sum(0), 1)
    return float(np.mean(np.where(r + pr > 0, 2 * r * pr / np.maximum(r + pr, 1e-12), 0)))
D = WaferData()
def evaluate(name, srcs):
    L = np.load(f"{ROOT}/models/{name}/logits.npz")
    Yv = np.concatenate([R[f"{s}_validation_Y"] for s in srcs]).astype(bool); Pv = sig(np.concatenate([L[f"{s}_validation"] for s in srcs]))
    t = best_thr(Yv, Pv); out = {"thresholds": dict(zip(LABELS, t.round(3).tolist()))}
    # MixedWM38 test
    Y = R["mwm_test_Y"].astype(bool); B = sig(L["mwm_test"]) >= t; n = Y.sum(1); ex = (Y == B).all(1)
    f = label_f1(Y, B); mask = Y.sum(0) > 0
    bs = [label_f1(Y[i], B[i])[mask].mean() for i in (rng.integers(0, len(Y), len(Y)) for _ in range(1000))]
    out["mwm"] = {"label_f1": dict(zip(LABELS, f.round(3).tolist())), "mean_label_f1": float(f[mask].mean()), "mean_label_f1_ci": np.quantile(bs, [.025, .975]).round(3).tolist(),
        "exact_match": float(ex.mean()), "exact_match_by_n_defects": {int(k): round(float(ex[n == k].mean()), 3) for k in range(5) if (n == k).any()},
        "n_maps_by_n_defects": {int(k): int((n == k).sum()) for k in range(5)},
        "missed_any_defect_type": float((Y & ~B).any(1)[n > 0].mean()), "called_clean_but_defective": float((~B.any(1) & (n > 0)).mean()),
        "extra_type_called": float((B & ~Y).any(1).mean())}
    pairs = {}
    for a_, b_ in [("Scratch", "Edge-Loc"), ("Scratch", "Loc"), ("Scratch", "Center"), ("Edge-Ring", "Loc"), ("Donut", "Scratch"), ("Edge-Loc", "Loc")]:
        ia, ib = LABELS.index(a_), LABELS.index(b_); m = Y[:, ia] & Y[:, ib]
        if m.any(): pairs[f"{a_}+{b_}"] = {"maps": int(m.sum()), "both_found": round(float((B[m, ia] & B[m, ib]).mean()), 3), "exact": round(float(ex[m].mean()), 3)}
    out["mwm"]["pairs"] = pairs
    # WM-811K test, collapsed to 9 classes
    Pw = sig(L["wm_test"]); over = Pw >= t
    pred = np.where(over.any(1), 1 + np.argmax(np.where(over, Pw, -1), 1), 0)
    yt = D.y_all[R["wm_test_rows"]]; lots = D.lot[R["wm_test_rows"]]; ul, inv = np.unique(lots, return_inverse=True)
    groups = [np.flatnonzero(inv == g) for g in range(len(ul))]; bsw = []
    for _ in range(300):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]); bsw.append(macro9(yt[idx], pred[idx]))
    out["wm811k"] = {"macro_f1_9class": macro9(yt, pred), "macro_f1_ci": np.quantile(bsw, [.025, .975]).round(3).tolist(),
        "recall": {CLASSES[k]: round(float((pred[yt == k] == k).mean()), 3) for k in range(9)},
        "maps_with_2plus_types_called": int((over.sum(1) >= 2).sum())}
    return out
res = {}
for name, srcs in [("ml_mwm", ["mwm"]), ("ml_joint", ["wm", "mwm"])]:
    if os.path.exists(f"{ROOT}/models/{name}/logits.npz"): res[name] = evaluate(name, srcs)
json.dump(res, open(f"{ROOT}/reports/multilabel_eval.json", "w"), indent=1); print(json.dumps(res, indent=1))
