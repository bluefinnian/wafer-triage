"""Can two type models together name mixed defects better without losing real wafers?
Averages the per-type probabilities of the shipped multi-label model and the synthetic-trained one
(models/synth_exp/ml_joint_synth_s0, same recipe plus synthetic maps), with weight w on the synthetic model.
Thresholds per type are chosen on WM-811K + MixedWM38 validation only (as eval_multilabel_synth.py does), and
w is chosen on validation too: the largest w whose real-data validation exact-set rate is within 0.2 points of
the shipped model's, ties broken by synthetic-validation mixed exact (seed 202). Then everything is scored once
on the test sets, with paired bootstrap intervals against the shipped model.

    python src/eval_multilabel_ensemble.py   -> reports/synth/eval_multilabel_ensemble.json"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wt_data import to_tensor, ROOT
from wt_model import Classifier
from synth_wafer import DEFECTS
from eval_multilabel_lib import best_thr, macro9
from eval_multilabel_synth import types_report

A = os.path.join(ROOT, "models", "final", "multilabel.pt"); B = os.path.join(ROOT, "models", "synth_exp", "ml_joint_synth_s0", "model.pt")
WS = [0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0]


def probs(path, X, bs=2048):
    m = Classifier(n_classes=8); m.load_state_dict(torch.load(path, weights_only=True)); m.eval()
    with torch.no_grad(): L = torch.cat([m(to_tensor(X[i:i + bs])) for i in range(0, len(X), bs)]).numpy()
    return 1 / (1 + np.exp(-L))


def paired(a, b, n=2000, seed=20261218):
    """Mean of b - a with a 95% bootstrap interval (resampling maps)."""
    rng = np.random.default_rng(seed); d = b.astype(float) - a.astype(float); bo = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return dict(diff=round(float(d.mean()), 4), ci95=[round(float(np.percentile(bo, 2.5)), 4), round(float(np.percentile(bo, 97.5)), 4)])


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("NTHREADS", 4)))
    R = {**np.load(f"{ROOT}/data/wm/multilabel52_validation.npz"), **np.load(f"{ROOT}/data/wm/multilabel52_test.npz")}
    SV = np.load(f"{ROOT}/data/synth/validation.npz"); ST = np.load(f"{ROOT}/data/synth_heldout/test.npz")
    ok = ~(R["mwm_test_X"] == 3).any((1, 2)); okv = ~(R["mwm_validation_X"] == 3).any((1, 2))
    sets = {"wm_val": R["wm_validation_X"], "mwm_val": R["mwm_validation_X"], "syn_val": SV["X52"],
            "wm_test": R["wm_test_X"], "mwm_test": R["mwm_test_X"][ok], "syn_test": ST["X52"]}
    PA = {k: probs(A, X) for k, X in sets.items()}; PB = {k: probs(B, X) for k, X in sets.items()}
    Yv = np.concatenate([R["wm_validation_Y"], R["mwm_validation_Y"]]).astype(bool)
    Ymv = R["mwm_validation_Y"][okv].astype(bool)
    Ysv = SV["Y"].astype(bool); mixv = Ysv.sum(1) > 1
    sel = []
    for w in WS:
        mix = lambda k: (1 - w) * PA[k] + w * PB[k]
        t = best_thr(Yv, np.concatenate([mix("wm_val"), mix("mwm_val")]))
        mwm_ex = float(((mix("mwm_val")[okv] >= t) == Ymv).all(1).mean())
        syn_ex = float(((mix("syn_val") >= t) == Ysv).all(1)[mixv].mean())
        sel.append(dict(w=w, thresholds=t.round(3).tolist(), mwm_val_exact=round(mwm_ex, 4), synth_val_mixed_exact=round(syn_ex, 4)))
        print(sel[-1], flush=True)
    base = sel[0]["mwm_val_exact"]
    cands = [s for s in sel if s["mwm_val_exact"] >= base - 0.002]
    pick = max(cands, key=lambda s: (s["synth_val_mixed_exact"], -s["w"]))
    out = {"note": __doc__.strip().splitlines()[0], "selection_on_validation": sel, "picked_w": pick["w"],
           "rule": "largest synthetic-validation mixed exact among weights whose MixedWM38 validation exact is within 0.2 pts of the shipped model"}
    Ymt = R["mwm_test_Y"][ok].astype(bool); Yst = ST["Y"].astype(bool); mixt = Yst.sum(1) > 1
    Yw = R["wm_test_Y"].astype(bool); yt = np.where(Yw.any(1), 1 + Yw.argmax(1), 0)
    rows = {}
    for name, w in [("shipped", 0.0), ("ensemble", pick["w"]), ("synthetic_model_alone", 1.0)]:
        s = next(x for x in sel if x["w"] == w); t = np.array(s["thresholds"])
        mix = lambda k: (1 - w) * PA[k] + w * PB[k]
        Bm = mix("mwm_test") >= t; Bs = mix("syn_test") >= t; Pw = mix("wm_test"); over = Pw >= t
        pred = np.where(over.any(1), 1 + np.argmax(np.where(over, Pw, -1), 1), 0)
        rows[name] = dict(w=w, mixedwm38_test=types_report(Ymt, Bm), wm811k_test_macro_f1_9class=macro9(yt, pred),
                          synthetic_test=types_report(Yst, Bs),
                          synthetic_test_mixed_exact=float((Bs == Yst).all(1)[mixt].mean()),
                          _mwm_exact_vec=(Bm == Ymt).all(1), _syn_mixed_vec=(Bs == Yst).all(1)[mixt])
    for name in ("ensemble", "synthetic_model_alone"):
        rows[name]["vs_shipped"] = dict(mixedwm38_exact=paired(rows["shipped"]["_mwm_exact_vec"], rows[name]["_mwm_exact_vec"]),
                                        synthetic_mixed_exact=paired(rows["shipped"]["_syn_mixed_vec"], rows[name]["_syn_mixed_vec"]))
    for r in rows.values(): r.pop("_mwm_exact_vec"); r.pop("_syn_mixed_vec")
    out["test"] = rows
    for k, r in rows.items():
        print(k, "w=%.2f WM macro-F1 %.4f | MWM exact %.4f | synth exact %.4f | synth MIXED exact %.4f" % (
            r["w"], r["wm811k_test_macro_f1_9class"], r["mixedwm38_test"]["exact_set"], r["synthetic_test"]["exact_set"], r["synthetic_test_mixed_exact"]),
            r.get("vs_shipped", ""))
    json.dump(out, open(f"{ROOT}/reports/synth/eval_multilabel_ensemble.json", "w"), indent=1)
