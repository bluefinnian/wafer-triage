"""Compare multi-label type models on WM-811K test, MixedWM38 test and the held-out synthetic test set.
Same rules as eval_multilabel.py: per-label thresholds chosen on WM-811K + MixedWM38 validation (max F1 per label),
WM-811K collapsed to 9 classes (no label over threshold -> none, else the top label). The synthetic test set is
only scored, never used to choose thresholds.

    python src/eval_multilabel_synth.py models/final/multilabel.pt models/synth_exp/ml_joint_synth_s0/model.pt"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wt_data import to_tensor, CLASSES, ROOT
from wt_model import Classifier
from synth_wafer import DEFECTS
from eval_multilabel_lib import best_thr, label_f1, macro9


def sig(x): return 1 / (1 + np.exp(-x))


def logits(model, X, bs=2048):
    with torch.no_grad(): return torch.cat([model(to_tensor(X[i:i + bs])) for i in range(0, len(X), bs)]).numpy()


def types_report(Y, B):
    n = Y.sum(1); ex = (Y == B).all(1); f = label_f1(Y, B); mask = Y.sum(0) > 0
    return {"mean_label_f1": float(f[mask].mean()), "label_f1": dict(zip(DEFECTS, f.round(3).tolist())), "exact_set": float(ex.mean()),
            "exact_set_by_n_types": {int(k): round(float(ex[n == k].mean()), 3) for k in range(5) if (n == k).any()},
            "missed_a_type": float((Y & ~B).any(1)[n > 0].mean()), "extra_type_called": float((B & ~Y).any(1).mean()),
            "defect_called_clean": float((~B.any(1) & (n > 0)).sum() / max((n > 0).sum(), 1))}


def evaluate(path):
    R = {**np.load(f"{ROOT}/data/wm/multilabel52_validation.npz"), **np.load(f"{ROOT}/data/wm/multilabel52_test.npz")}
    S = np.load(f"{ROOT}/data/synth_heldout/test.npz")
    m = Classifier(n_classes=8); m.load_state_dict(torch.load(path, weights_only=True)); m.eval()
    Yv = np.concatenate([R["wm_validation_Y"], R["mwm_validation_Y"]]).astype(bool)
    Pv = sig(np.concatenate([logits(m, R["wm_validation_X"]), logits(m, R["mwm_validation_X"])])); t = best_thr(Yv, Pv)
    out = {"model": os.path.relpath(path, ROOT), "thresholds": dict(zip(DEFECTS, t.round(3).tolist()))}
    ok = ~(R["mwm_test_X"] == 3).any((1, 2))
    out["mixedwm38_test"] = types_report(R["mwm_test_Y"][ok].astype(bool), sig(logits(m, R["mwm_test_X"][ok])) >= t)
    Pw = sig(logits(m, R["wm_test_X"])); over = Pw >= t; pred = np.where(over.any(1), 1 + np.argmax(np.where(over, Pw, -1), 1), 0)
    Yw = R["wm_test_Y"].astype(bool); yt = np.where(Yw.any(1), 1 + Yw.argmax(1), 0)
    out["wm811k_test"] = {"macro_f1_9class": macro9(yt, pred)}
    out["synthetic_test"] = types_report(S["Y"].astype(bool), sig(logits(m, S["X52"])) >= t)
    return out


if __name__ == "__main__":
    res = [evaluate(p) for p in sys.argv[1:]]
    for r in res:
        print(r["model"], "WM-811K macro-F1 %.4f | MixedWM38 exact %.4f label-F1 %.4f | synthetic exact %.4f label-F1 %.4f" % (
            r["wm811k_test"]["macro_f1_9class"], r["mixedwm38_test"]["exact_set"], r["mixedwm38_test"]["mean_label_f1"],
            r["synthetic_test"]["exact_set"], r["synthetic_test"]["mean_label_f1"]))
    os.makedirs(f"{ROOT}/reports/synth", exist_ok=True); json.dump(res, open(f"{ROOT}/reports/synth/eval_multilabel.json", "w"), indent=1)
