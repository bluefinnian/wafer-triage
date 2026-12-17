"""Evaluate trained classifiers on the lot-grouped TEST split.

- Temperature scaling fitted on VALIDATION logits only (one scalar T, NLL minimised).
- Per-class recall/F1 and macro-F1 with 95% CIs from 2,000 bootstrap resamples of test LOTS.
- Paired lot bootstrap for macro-F1 differences between models.
- Calibration: reliability curve (15 equal-width bins of top-class confidence) and ECE, before and after scaling.
Usage: evaluate.py OUTDIR name=path/to/model.pt [name=path ...]"""
import sys, os, json
import numpy as np
import torch
from wt_data import WaferData, to_tensor, CLASSES
from wt_model import Classifier

OUT = sys.argv[1]; models = dict(s.split("=", 1) for s in sys.argv[2:])
os.makedirs(OUT, exist_ok=True); torch.set_num_threads(4)
D = WaferData(); S = D.split()
K = 9; B = 2000

def logits_of(path, rows, bs=4096):
    m = Classifier(); m.load_state_dict(torch.load(path, weights_only=True)); m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(rows), bs): out.append(m(to_tensor(D.maps[rows[i:i + bs]])))
    return torch.cat(out).numpy()

def fit_T(lv, yv):
    lt = torch.tensor(lv); yt = torch.tensor(yv); logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=200)
    def cl():
        opt.zero_grad(); l = torch.nn.functional.cross_entropy(lt / logT.exp(), yt); l.backward(); return l
    opt.step(cl); return float(logT.exp())

def softmax(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def mets(C):
    tp = np.diag(C).astype(float); sup = C.sum(1); pr = C.sum(0)
    r = np.divide(tp, sup, out=np.zeros(K), where=sup > 0); p = np.divide(tp, pr, out=np.zeros(K), where=pr > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros(K), where=(p + r) > 0)
    return {"macro_f1": f.mean(), "balanced_accuracy": r.mean(), **{"recall_" + c: r[j] for j, c in enumerate(CLASSES)},
            **{"f1_" + c: f[j] for j, c in enumerate(CLASSES)}, **{"precision_" + c: p[j] for j, c in enumerate(CLASSES)}}

def reliability(prob, y, nb=15):
    conf = prob.max(1); corr = prob.argmax(1) == y; edges = np.linspace(0, 1, nb + 1); rows = []; ece = 0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum(): rows.append({"lo": lo, "hi": hi, "n": int(m.sum()), "conf": float(conf[m].mean()), "acc": float(corr[m].mean())}); ece += m.mean() * abs(conf[m].mean() - corr[m].mean())
    return {"ece": float(ece), "bins": rows}

te = S["test"]; yt = D.y_all[te]; va = S["validation"]; yv = D.y_all[va]
ul, inv = np.unique(D.lot[te], return_inverse=True)
rng = np.random.default_rng(20261217); W = rng.multinomial(len(ul), np.full(len(ul), 1 / len(ul)), size=B)
res = {"test_maps": int(len(te)), "test_lots": int(len(ul))}; boots = {}
for name, path in models.items():
    lv = logits_of(path, va); T = fit_T(lv, yv); lt = logits_of(path, te)
    pr_raw, pr = softmax(lt), softmax(lt / T); pred = pr.argmax(1)
    np.savez(os.path.join(OUT, f"test_outputs_{name}.npz"), rows=te, y=yt, logits=lt, T=T)
    per_lot = np.zeros((len(ul), K * K)); np.add.at(per_lot, (inv, yt * K + pred), 1)
    point = mets(per_lot.sum(0).reshape(K, K)); bm = [mets((w @ per_lot).reshape(K, K)) for w in W]
    boots[name] = np.array([b["macro_f1"] for b in bm])
    res[name] = {"temperature": T, "confusion": per_lot.sum(0).reshape(K, K).astype(int).tolist(),
                 "metrics": {k: {"value": float(point[k]), "ci95": [float(np.percentile([b[k] for b in bm], 2.5)), float(np.percentile([b[k] for b in bm], 97.5))]} for k in point},
                 "calibration_raw": reliability(pr_raw, yt), "calibration_scaled": reliability(pr, yt)}
    print(name, "T=%.2f" % T, "macroF1 %.3f [%.3f, %.3f]" % (point["macro_f1"], *res[name]["metrics"]["macro_f1"]["ci95"]),
          "ECE raw %.3f scaled %.3f" % (res[name]["calibration_raw"]["ece"], res[name]["calibration_scaled"]["ece"]), flush=True)
names = list(models)
res["paired_differences"] = {f"{b}-{a}": {"value": float(res[b]["metrics"]["macro_f1"]["value"] - res[a]["metrics"]["macro_f1"]["value"]),
                                          "ci95": [float(np.percentile(boots[b] - boots[a], 2.5)), float(np.percentile(boots[b] - boots[a], 97.5))]}
                             for i, a in enumerate(names) for b in names[i + 1:]}
print(json.dumps(res["paired_differences"]))
json.dump(res, open(os.path.join(OUT, "evaluation.json"), "w"), indent=1)
