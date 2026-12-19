"""Can the two averaged type models name mixed defects better if each map is also scored rotated and flipped?
Defect types are rotation and flip invariant (training already augments with random 90-degree turns and flips), so
the per-type probabilities can be averaged over several views of the same map at inference time, with no retraining.

Options compared: views in {1 (as shipped in PR 3), 4 (the four 90-degree turns), 8 (turns x mirror)} crossed with
the synthetic-model weight w. For each option the per-type thresholds are set on WM-811K + MixedWM38 validation
(best F1 per type, as before). The option is chosen on validation only, by a rule fixed before looking at test:
  keep options whose MixedWM38 validation exact-set rate AND WM-811K validation macro-F1 are each within 0.2 points
  of the currently shipped setting (1 view, w=0.6); among those take the best synthetic-validation mixed exact
  rate; ties go to fewer views, then smaller w.
Then the chosen option is scored once on the test sets, with paired bootstrap intervals against the shipped
setting and the original single model, plus a per-combination breakdown on the real MixedWM38 test maps.

    python src/eval_multilabel_tta.py   -> reports/synth/eval_multilabel_tta.json"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wt_data import to_tensor, ROOT
from wt_model import Classifier
from synth_wafer import DEFECTS
from eval_multilabel_lib import best_thr, macro9
from eval_multilabel_synth import types_report
from eval_multilabel_ensemble import paired

A = os.path.join(ROOT, "models", "final", "multilabel.pt"); B = os.path.join(ROOT, "models", "synth_exp", "ml_joint_synth_s0", "model.pt")
WS = [0.0, 0.25, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0]
VIEWS = {1: [(0, False)], 4: [(k, False) for k in range(4)], 8: [(k, f) for k in range(4) for f in (False, True)]}
SHIPPED = (1, 0.6)


def view_probs(path, X, bs=2048):
    """Sigmoid outputs for all 8 views, shape (8, N, 8); view order (turn k, mirrored) as in VIEWS[8]."""
    m = Classifier(n_classes=8); m.load_state_dict(torch.load(path, weights_only=True)); m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = to_tensor(X[i:i + bs]); v = []
            for k, f in VIEWS[8]:
                xr = torch.rot90(x, k, dims=(2, 3)); v.append(torch.sigmoid(m(torch.flip(xr, dims=(3,)) if f else xr)))
            out.append(torch.stack(v))
    return torch.cat(out, 1).numpy()


def pick_views(P, n):
    idx = [VIEWS[8].index(v) for v in VIEWS[n]]; return P[idx].mean(0)


def wm_macro(Yw, Pw, t):
    yt = np.where(Yw.any(1), 1 + Yw.argmax(1), 0); over = Pw >= t
    return macro9(yt, np.where(over.any(1), 1 + np.argmax(np.where(over, Pw, -1), 1), 0))


def combo_name(y): return " + ".join(d for d, b in zip(DEFECTS, y) if b) or "none"


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("NTHREADS", 4)))
    R = {**np.load(f"{ROOT}/data/wm/multilabel52_validation.npz"), **np.load(f"{ROOT}/data/wm/multilabel52_test.npz")}
    SV = np.load(f"{ROOT}/data/synth/validation.npz"); ST = np.load(f"{ROOT}/data/synth_heldout/test.npz")
    ok = ~(R["mwm_test_X"] == 3).any((1, 2)); okv = ~(R["mwm_validation_X"] == 3).any((1, 2))
    X = {"wm_val": R["wm_validation_X"], "mwm_val": R["mwm_validation_X"][okv], "syn_val": SV["X52"],
         "wm_test": R["wm_test_X"], "mwm_test": R["mwm_test_X"][ok], "syn_test": ST["X52"]}
    Y = {"wm_val": R["wm_validation_Y"], "mwm_val": R["mwm_validation_Y"][okv], "syn_val": SV["Y"],
         "wm_test": R["wm_test_Y"], "mwm_test": R["mwm_test_Y"][ok], "syn_test": ST["Y"]}
    Y = {k: v.astype(bool) for k, v in Y.items()}
    PA = {k: view_probs(A, x) for k, x in X.items()}; PB = {k: view_probs(B, x) for k, x in X.items()}
    print("scored all views", flush=True)

    def mix(k, n, w): return (1 - w) * pick_views(PA[k], n) + w * pick_views(PB[k], n)

    sel = []
    for n in VIEWS:
        for w in WS:
            t = best_thr(np.concatenate([Y["wm_val"], Y["mwm_val"]]), np.concatenate([mix("wm_val", n, w), mix("mwm_val", n, w)]))
            mixv = Y["syn_val"].sum(1) > 1
            sel.append(dict(views=n, w=w, thresholds=t.round(3).tolist(),
                            mwm_val_exact=round(float(((mix("mwm_val", n, w) >= t) == Y["mwm_val"]).all(1).mean()), 4),
                            wm_val_macro_f1=round(float(wm_macro(Y["wm_val"], mix("wm_val", n, w), t)), 4),
                            synth_val_mixed_exact=round(float(((mix("syn_val", n, w) >= t) == Y["syn_val"]).all(1)[mixv].mean()), 4)))
            print({k: v for k, v in sel[-1].items() if k != "thresholds"}, flush=True)
    ref = next(s for s in sel if (s["views"], s["w"]) == SHIPPED)
    cands = [s for s in sel if s["mwm_val_exact"] >= ref["mwm_val_exact"] - 0.002 and s["wm_val_macro_f1"] >= ref["wm_val_macro_f1"] - 0.002]
    pick = max(cands, key=lambda s: (s["synth_val_mixed_exact"], -s["views"], -s["w"]))
    out = {"note": __doc__.strip().splitlines()[0], "selection_on_validation": sel, "picked": {"views": pick["views"], "w": pick["w"]},
           "rule": "best synthetic-validation mixed exact among options whose MixedWM38 validation exact and WM-811K validation "
                   "macro-F1 are each within 0.2 pts of the shipped setting (1 view, w=0.6); ties to fewer views, then smaller w"}

    mixt = Y["syn_test"].sum(1) > 1; rows, vec = {}, {}
    for name, (n, w) in [("single_model", (1, 0.0)), ("shipped_pr3", SHIPPED), ("picked", (pick["views"], pick["w"]))]:
        t = np.array(next(s for s in sel if (s["views"], s["w"]) == (n, w))["thresholds"])
        Bm = mix("mwm_test", n, w) >= t; Bs = mix("syn_test", n, w) >= t
        rows[name] = dict(views=n, w=w, thresholds=dict(zip(DEFECTS, t.tolist())),
                          wm811k_test_macro_f1_9class=round(float(wm_macro(Y["wm_test"], mix("wm_test", n, w), t)), 4),
                          mixedwm38_test=types_report(Y["mwm_test"], Bm), synthetic_test=types_report(Y["syn_test"], Bs),
                          synthetic_test_mixed_exact=round(float((Bs == Y["syn_test"]).all(1)[mixt].mean()), 4))
        vec[name] = ((Bm == Y["mwm_test"]).all(1), (Bs == Y["syn_test"]).all(1)[mixt])
    for name in ("shipped_pr3", "picked"):
        rows[name]["vs_single_model"] = dict(mixedwm38_exact=paired(vec["single_model"][0], vec[name][0]),
                                             synthetic_mixed_exact=paired(vec["single_model"][1], vec[name][1]))
    rows["picked"]["vs_shipped_pr3"] = dict(mixedwm38_exact=paired(vec["shipped_pr3"][0], vec["picked"][0]),
                                            synthetic_mixed_exact=paired(vec["shipped_pr3"][1], vec["picked"][1]))
    out["test"] = rows

    # per-combination breakdown on the real MixedWM38 test maps (every combination also occurs in training)
    names = np.array([combo_name(y) for y in Y["mwm_test"]]); per = []
    for c in sorted(set(names), key=lambda c: (c.count("+"), c)):
        m = names == c
        per.append(dict(combination=c, n_types=0 if c == "none" else c.count("+") + 1, maps=int(m.sum()),
                        **{f"exact_{k}": round(float(vec[k][0][m].mean()), 3) for k in vec}))
    out["mixedwm38_test_by_combination"] = per
    for k, r in rows.items():
        print(k, "views=%d w=%.2f | WM macro-F1 %.4f | MWM exact %.4f | synth MIXED exact %.4f" % (
            r["views"], r["w"], r["wm811k_test_macro_f1_9class"], r["mixedwm38_test"]["exact_set"], r["synthetic_test_mixed_exact"]),
            r.get("vs_shipped_pr3", ""))
    json.dump(out, open(f"{ROOT}/reports/synth/eval_multilabel_tta.json", "w"), indent=1)
