"""Compare 9-class CNNs on real and faint defects (CNN-level, the first stage of the no-reviewer pipeline).

For each model: temperature fitted on WM-811K validation lots (original labels, as for the shipped model), and the
"defect" threshold on P(any defect) set on validation for 1% missed defects (checker_fit.threshold), then on held-out
sets only:
  wm_test            WM-811K test lots: macro-F1 (original labels and cleaned labels v1, excluded maps left out),
                     missed defects and good wafers flagged (cleaned labels)
  wm_test_faint      WM-811K test defects in the faintest quarter of their class (share of failing dies on the wafer,
                     cut-offs from the training lots): missed share
  mwm_test           MixedWM38 test split (52x52 -> 32x32 as in deployment): any-defect miss, normal wafers flagged,
                     single-type maps named right
  synth_stress       held-out synthetic stress grid: missed share by pattern fill; faint = fill <= 0.35
  synth_test         held-out synthetic test set: missed defects and good wafers flagged (single-type maps)
Usage: python eval_faint.py out.json name=path/model.pt [name=path ...]"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wt_data import to_tensor, ROOT, CLASSES
from wt_model import Classifier
from wt_infer import resize32
from clean_labels import load_clean_wm
from checker_fit import threshold

D = f"{ROOT}/data/wm"; M = np.load(f"{D}/labelled32_maps.npy", mmap_mode="r"); y = np.load(f"{D}/labelled32_meta.npz")["label"]
sp = {k: np.loadtxt(f"{D}/grouped_by_lot/{k}.txt", dtype=int) for k in ["train", "validation", "test"]}
yc, keep = load_clean_wm()
va, te = sp["validation"], sp["test"]; Xv, Xt = np.asarray(M[va]), np.asarray(M[te])
dens = lambda X: (X == 2).sum((1, 2)) / np.maximum((X > 0).sum((1, 2)), 1)
Xtr = np.asarray(M[sp["train"]]); dtr = dens(Xtr); ytr = y[sp["train"]]
cut = {k: float(np.quantile(dtr[ytr == k], 0.25)) for k in range(1, 9)}; del Xtr
dt = dens(Xt); faint_t = np.array([(yy > 0) and d <= cut[yy] for yy, d in zip(yc[te], dt)]) & keep[te]
R = {s: np.load(f"{D}/multilabel52_{s}.npz") for s in ["test"]}
Xm = np.stack([resize32(x) for x in R["test"]["mwm_test_X"]]); Ym = R["test"]["mwm_test_Y"]; nm = Ym.sum(1)
ST = np.load(f"{ROOT}/data/synth_heldout/stress.npz"); sp_ = json.loads(str(ST["params"]))
fill = np.array([next(iter(p["patterns"].values()))["fill"] if p["patterns"] else np.nan for p in sp_]); sy = ST["y9"]
SX = np.load(f"{ROOT}/data/synth_heldout/test.npz"); single = SX["y9"] >= 0


def mf1(yy, pp):
    C = np.bincount(yy * 9 + pp, minlength=81).reshape(9, 9); tp = np.diag(C).astype(float)
    r = tp / np.maximum(C.sum(1), 1); pr = tp / np.maximum(C.sum(0), 1)
    return float(np.mean(np.where(r + pr > 0, 2 * r * pr / np.maximum(r + pr, 1e-12), 0)))


def logits(m, X, bs=2048):
    with torch.no_grad(): return torch.cat([m(to_tensor(X[i:i + bs])) for i in range(0, len(X), bs)]).numpy()


def soft(L, T): z = L / T; z = np.exp(z - z.max(1, keepdims=True)); return z / z.sum(1, keepdims=True)


def fit_T(L, yy):
    Ts = np.exp(np.linspace(np.log(0.3), np.log(3), 200)); nll = [-np.log(soft(L, T)[np.arange(len(yy)), yy] + 1e-12).mean() for T in Ts]
    return float(Ts[int(np.argmin(nll))])


def evaluate(path):
    m = Classifier(); m.load_state_dict(torch.load(path, weights_only=True)); m.eval()
    Lv = logits(m, Xv); T = fit_T(Lv, y[va]); thr = threshold(1 - soft(Lv, T)[:, 0], y[va] > 0)
    Pt = soft(logits(m, Xt), T); call = 1 - Pt[:, 0] >= thr; pred = Pt.argmax(1); k = keep[te]; d = (yc[te] > 0) & k; g = (yc[te] == 0) & k
    Pm = soft(logits(m, Xm), T); cm = 1 - Pm[:, 0] >= thr; one = nm == 1
    Ps = soft(logits(m, ST["X32"]), T); cs = 1 - Ps[:, 0] >= thr
    Px = soft(logits(m, SX["X32"]), T); cx = 1 - Px[:, 0] >= thr
    stress = {f"{f:g}": float(1 - cs[(sy > 0) & (fill == f)].mean()) for f in sorted(set(fill[sy > 0]))}
    return {"temperature": T, "defect_threshold": thr,
            "wm_test": {"macro_f1_original": mf1(y[te], pred), "macro_f1_cleaned": mf1(yc[te][k], pred[k]),
                        "miss_rate": float((d & ~call).sum() / d.sum()), "good_flagged": float((g & call).sum() / g.sum()),
                        "missed": int((d & ~call).sum())},
            "wm_test_faint": {"maps": int(faint_t.sum()), "miss_rate": float((faint_t & ~call).sum() / faint_t.sum())},
            "mwm_test": {"any_defect_miss": float((~cm[nm > 0]).mean()), "normal_flagged": float(cm[nm == 0].mean()),
                         "single_type_right": float((Pm[one].argmax(1) == Ym[one].argmax(1) + 1).mean())},
            "synth_stress": {"miss_by_fill": stress, "faint_miss": float(1 - cs[(sy > 0) & (fill <= 0.35)].mean()),
                             "strong_miss": float(1 - cs[(sy > 0) & (fill >= 0.5)].mean()), "none_flagged": float(cs[sy == 0].mean())},
            "synth_test": {"miss": float(1 - cx[single & (SX["y9"] > 0)].mean()), "none_flagged": float(cx[SX["y9"] == 0].mean()),
                           "macro_f1": mf1(SX["y9"][single].astype(int), Px[single].argmax(1))}}


if __name__ == "__main__":
    out = sys.argv[1]; res = json.load(open(out)) if os.path.exists(out) else {}
    res["_faint_cutoffs_share_failing"] = {CLASSES[k]: v for k, v in cut.items()}
    for a in sys.argv[2:]:
        name, path = a.split("=", 1); res[name] = evaluate(path); print(name, json.dumps(res[name]), flush=True)
        json.dump(res, open(out, "w"), indent=1)
