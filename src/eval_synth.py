"""Score 9-class CNNs on three test sets: WM-811K test lots, MixedWM38 test split, and the held-out synthetic test set
(plus the synthetic stress grid). Used to compare the shipped model with models trained with and without synthetic data.

For each model:
  - WM-811K test: macro-F1 over the 9 classes (the project's headline metric) and per-class F1.
  - Defect detection with the no-reviewer rule: threshold on P(any defect) = 1 - P(none), chosen on WM-811K
    VALIDATION lots for a 1% miss rate (same rule as no_review.py). Miss rate and false-alarm rate are then reported
    on WM-811K test, MixedWM38 test (52x52 maps resized to 32x32) and the synthetic test set.
  - Synthetic test: macro-F1 on single-type maps, detection miss rate on 2-4 type mixtures, and whether the top
    defect class is one of the true types.
  - Stress grid: share of maps called correctly, by class x background noise x pattern strength x grid size.
Temperature scaling is not applied (argmax and the threshold rule are unaffected by it up to the threshold value).
The held-out synthetic files are only read here, never by a training script.

    python src/eval_synth.py models/final/model.pt models/synth_exp/*/model.pt"""
import glob, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wt_data import to_tensor, CLASSES, ROOT
from wt_model import Classifier
from synth_wafer import resize, DEFECTS

D = f"{ROOT}/data/wm"


def logits(model, X, bs=4096):
    with torch.no_grad(): return torch.cat([model(to_tensor(X[i:i + bs])) for i in range(0, len(X), bs)]).numpy()


def softmax(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def f1_per_class(y, p, k=9):
    C = np.bincount(y * k + p, minlength=k * k).reshape(k, k); tp = np.diag(C).astype(float)
    r = tp / np.maximum(C.sum(1), 1); pr = tp / np.maximum(C.sum(0), 1)
    return np.where(r + pr > 0, 2 * r * pr / np.maximum(r + pr, 1e-12), 0)


def load_sets():
    M = np.load(f"{D}/labelled32_maps.npy", mmap_mode="r"); y = np.load(f"{D}/labelled32_meta.npz")["label"]
    sp = {k: np.loadtxt(f"{D}/grouped_by_lot/{k}.txt", dtype=int) for k in ["validation", "test"]}
    S = {"wm_val": (np.asarray(M[sp["validation"]]), y[sp["validation"]]), "wm_test": (np.asarray(M[sp["test"]]), y[sp["test"]])}
    z = np.load(f"{D}/multilabel52_test.npz"); ok = ~(z["mwm_test_X"] == 3).any((1, 2))
    S["mwm_test"] = (np.stack([resize(m, 32) for m in z["mwm_test_X"][ok]]), z["mwm_test_Y"][ok].astype(bool))
    for n in ["test", "stress"]:
        t = np.load(f"{ROOT}/data/synth_heldout/{n}.npz"); S["syn_" + n] = (t["X32"], t["Y"].astype(bool), t["y9"], json.loads(str(t["params"])))
    return S


def evaluate(path, S):
    m = Classifier(); m.load_state_dict(torch.load(path, weights_only=True)); m.eval()
    P = {k: softmax(logits(m, v[0])) for k, v in S.items()}
    out = {"model": os.path.relpath(path, ROOT)}
    # WM-811K
    yv, yt = S["wm_val"][1], S["wm_test"][1]
    f = f1_per_class(yt, P["wm_test"].argmax(1)); out["wm_test_macro_f1"] = float(f.mean()); out["wm_test_f1"] = dict(zip(CLASSES, f.round(4).tolist()))
    pv = 1 - P["wm_val"][:, 0]; dv = pv[yv > 0]
    thr = float(np.quantile(dv, 0.01)); out["threshold_p_any_defect"] = thr        # 1% of validation defects fall below
    def det(p_any, is_def):
        return {"miss_rate": float((p_any[is_def] < thr).mean()), "false_alarm_rate": float((p_any[~is_def] >= thr).mean()) if (~is_def).any() else None,
                "n_defect": int(is_def.sum()), "n_good": int((~is_def).sum())}
    out["wm_test_detection"] = det(1 - P["wm_test"][:, 0], yt > 0)
    Ym = S["mwm_test"][1]; out["mwm_test_detection"] = det(1 - P["mwm_test"][:, 0], Ym.any(1))
    single = Ym.sum(1) == 1; top = P["mwm_test"][:, 1:].argmax(1)
    out["mwm_test_single_type_accuracy"] = float(Ym[single, top[single]].mean())
    out["mwm_test_mixed_top_type_in_set"] = float(Ym[Ym.sum(1) > 1, top[Ym.sum(1) > 1]].mean())
    # synthetic held-out test
    X, Y, y9, _ = S["syn_test"]; Ps = P["syn_test"]; s = y9 >= 0
    f = f1_per_class(y9[s].astype(int), Ps[s].argmax(1)); out["syn_test_macro_f1"] = float(f.mean()); out["syn_test_f1"] = dict(zip(CLASSES, f.round(4).tolist()))
    out["syn_test_detection"] = det(1 - Ps[:, 0], Y.any(1))
    mx = ~s; out["syn_test_mixed_miss_rate"] = float(((1 - Ps[mx, 0]) < thr).mean())
    out["syn_test_mixed_top_type_in_set"] = float(Y[mx, Ps[mx, 1:].argmax(1)].mean())
    # stress grid: correct = right class for defects (argmax), and "not flagged" for none (threshold rule)
    X, Y, y9, par = S["syn_stress"]; Pst = P["syn_stress"]
    called_def = (1 - Pst[:, 0]) >= thr; right = np.where(y9 == 0, ~called_def, Pst.argmax(1) == y9)
    detected = np.where(y9 == 0, ~called_def, called_def)
    keys = [(CLASSES[int(c)], p["noise"], (max(v["fill"] for v in p["patterns"].values()) if p["patterns"] else None), tuple(p["grid"])) for c, p in zip(y9, par)]
    cells = {}
    for k, r, d in zip(keys, right, detected):
        c = cells.setdefault("|".join(map(str, k)), [0, 0, 0]); c[0] += int(r); c[1] += int(d); c[2] += 1
    out["stress_cells"] = {k: {"right": v[0] / v[2], "detected": v[1] / v[2], "n": v[2]} for k, v in cells.items()}
    return out


if __name__ == "__main__":
    S = load_sets(); res = []
    for p in sys.argv[1:]:
        r = evaluate(p, S); res.append(r)
        print(json.dumps({k: v for k, v in r.items() if k not in ("stress_cells", "wm_test_f1", "syn_test_f1")}), flush=True)
    os.makedirs(f"{ROOT}/reports/synth", exist_ok=True)
    json.dump(res, open(f"{ROOT}/reports/synth/eval_models.json", "w"), indent=1)
