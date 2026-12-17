"""Single model vs ensembles of independently seeded CNNs, judged on what the no-reviewer mode needs:
the share of good wafers flagged as defects when the defect-miss rate is held at ~1% (threshold set on validation).
Writes reports/ensemble_eval.json; with --adopt, writes the best set into models/final/calibration.json."""
import sys, json, os, itertools
import numpy as np, torch
from wt_data import WaferData, to_tensor, CLASSES
from wt_model import Classifier
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = WaferData(); S = D.split(); torch.set_num_threads(4)
NAMES = {"s0": "supervised_s0", "s1": "supervised_s1", "s2": "supervised_s2", "semi": "semisup_s0"}
def logits(path, rows):
    m = Classifier(); m.load_state_dict(torch.load(path, weights_only=True)); m.eval()
    with torch.no_grad():
        return torch.cat([m(to_tensor(D.maps[rows[i:i + 4096]])) for i in range(0, len(rows), 4096)]).numpy()
yv, yt = D.y_all[S["validation"]], D.y_all[S["test"]]
L = {k: (logits(f"{ROOT}/models/{v}/model.pt", S["validation"]), logits(f"{ROOT}/models/{v}/model.pt", S["test"])) for k, v in NAMES.items()}
def sm(l): l = l - l.max(1, keepdims=True); e = np.exp(l); return e / e.sum(1, keepdims=True)
def fit_T(l, y):
    best = None
    for T in np.arange(0.4, 2.01, 0.01):
        nll = -np.log(sm(l / T)[np.arange(len(y)), y] + 1e-12).mean()
        if best is None or nll < best[1]: best = (float(T), nll)
    return best[0]
def macro_f1(y, p):
    C = np.bincount(y * 9 + p, minlength=81).reshape(9, 9); tp = np.diag(C).astype(float)
    r = tp / np.maximum(C.sum(1), 1); pr = tp / np.maximum(C.sum(0), 1)
    return float(np.mean(np.where(r + pr > 0, 2 * r * pr / np.maximum(r + pr, 1e-12), 0)))
def at_threshold(y, P, t):
    pd = 1 - P[:, 0]; pred = np.where(pd >= t, 1 + P[:, 1:].argmax(1), 0)
    miss = (y > 0) & (pred == 0); fa = (y == 0) & (pred > 0); caught = (y > 0) & (pred > 0)
    return {"miss_rate": float(miss.sum() / (y > 0).sum()), "misses": int(miss.sum()),
            "false_alarm_rate": float(fa.sum() / (y == 0).sum()), "false_alarms_per_day_5000": round(float(fa.mean()) * 5000),
            "type_right_when_caught": float((pred[caught] == y[caught]).mean())}
def thr_for(y, P, target=0.01):
    pd = np.sort(1 - P[(y > 0), 0])            # defect scores of true defects, ascending
    k = int(np.floor(target * len(pd)))        # may miss at most k defects
    return float(pd[k]) if k < len(pd) else 0.0
res = {}
for n in range(1, 5):
    for combo in itertools.combinations(NAMES, n):
        lv = sum(L[k][0] for k in combo) / n; lt = sum(L[k][1] for k in combo) / n
        T = fit_T(lv, yv); Pv, Pt = sm(lv / T), sm(lt / T); t = thr_for(yv, Pv)
        res["+".join(combo)] = {"T": T, "defect_threshold": t, "test_macro_f1": macro_f1(yt, Pt.argmax(1)),
                                "val": at_threshold(yv, Pv, t), "test": at_threshold(yt, Pt, t)}
        r = res["+".join(combo)]; print("+".join(combo), round(r["test_macro_f1"], 3), "val FA", round(r["val"]["false_alarm_rate"], 3), "test miss", round(r["test"]["miss_rate"], 4), "test FA", round(r["test"]["false_alarm_rate"], 3), flush=True)
json.dump(res, open(f"{ROOT}/reports/ensemble_eval.json", "w"), indent=1)
