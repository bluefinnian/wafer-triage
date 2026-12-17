"""Outside check on MixedWM38 (single-defect and normal maps, value-3 maps left out): defect-miss and
false-alarm rates of the no-reviewer rule, single model vs 4-model ensemble, using thresholds set on WM-811K validation."""
import sys, json, numpy as np, torch, pyarrow.parquet as pq
from wt_infer import resize32
from wt_data import to_tensor, CLASSES
from wt_model import Classifier
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); torch.set_num_threads(4)
X, Y = [], []
for f in sys.argv[1:]:
    t = pq.read_table(f); X.append(np.array(t.column("image").to_pylist(), dtype=np.uint8)); Y.append(np.array(t.column("label").to_pylist(), dtype=np.uint8))
X, Y = np.concatenate(X), np.concatenate(Y)
ORDER = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Scratch", "Random"]
k = Y.sum(1); keep = np.flatnonzero((k <= 1) & ~(X == 3).any((1, 2)))
y = np.array([0 if k[i] == 0 else CLASSES.index(ORDER[int(np.argmax(Y[i]))]) for i in keep])
x = to_tensor(np.stack([resize32(X[i]) for i in keep]))
E = json.load(open(f"{ROOT}/reports/ensemble_eval.json"))
def lg(name):
    m = Classifier(); m.load_state_dict(torch.load(f"{ROOT}/models/{name}/model.pt", weights_only=True)); m.eval()
    with torch.no_grad(): return m(x).numpy()
L = {k_: lg(v) for k_, v in {"s0": "supervised_s0", "s1": "supervised_s1", "s2": "supervised_s2", "semi": "semisup_s0"}.items()}
def sm(l): l = l - l.max(1, keepdims=True); e = np.exp(l); return e / e.sum(1, keepdims=True)
out = {"n": int(len(y)), "defects": int((y > 0).sum()), "normal": int((y == 0).sum())}
for combo in ["s0", "s0+s1+s2+semi"]:
    c = combo.split("+"); P = sm(sum(L[a] for a in c) / len(c) / E[combo]["T"]); t = E[combo]["defect_threshold"]
    pd = 1 - P[:, 0]; pred = np.where(pd >= t, 1 + P[:, 1:].argmax(1), 0)
    miss = (y > 0) & (pred == 0); fa = (y == 0) & (pred > 0)
    out[combo] = {"defect_threshold": t, "miss_rate": float(miss.sum() / (y > 0).sum()), "false_alarm_rate": float(fa.sum() / (y == 0).sum()),
                  "miss_rate_by_class": {CLASSES[j]: float(miss[y == j].mean()) for j in range(1, 9)},
                  "type_right_when_caught": float((pred[(y > 0) & (pred > 0)] == y[(y > 0) & (pred > 0)]).mean())}
json.dump(out, open(f"{ROOT}/reports/mixedwm38_noreview.json", "w"), indent=1); print(json.dumps(out, indent=1))
