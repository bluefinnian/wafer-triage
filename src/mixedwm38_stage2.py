"""Outside check of the second-stage checker (no lot context: MixedWM38 has no lots) on MixedWM38 single-defect + normal maps."""
import sys, os, json, pickle, numpy as np, torch, pyarrow.parquet as pq
from wt_infer import resize32
from wt_data import to_tensor, CLASSES
from wt_model import Classifier
from wt_shape import features
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); torch.set_num_threads(4)
X, Y = [], []
for f in sys.argv[1:]:
    t = pq.read_table(f); X.append(np.array(t.column("image").to_pylist(), dtype=np.uint8)); Y.append(np.array(t.column("label").to_pylist(), dtype=np.uint8))
X, Y = np.concatenate(X), np.concatenate(Y)
ORDER = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Scratch", "Random"]
k = Y.sum(1); keep = np.flatnonzero((k <= 1) & ~(X == 3).any((1, 2)))
y = np.array([0 if k[i] == 0 else CLASSES.index(ORDER[int(np.argmax(Y[i]))]) for i in keep])
c = json.load(open(f"{ROOT}/models/final/calibration.json"))
m = Classifier(); m.load_state_dict(torch.load(f"{ROOT}/models/final/model.pt", weights_only=True)); m.eval()
with torch.no_grad(): P = torch.softmax(m(to_tensor(np.stack([resize32(X[i]) for i in keep]))) / c["temperature"], 1).numpy()
F = np.stack([features(X[i]) for i in keep])
clf = pickle.load(open(f"{ROOT}/data/stage2_models.pkl", "rb"))["checker_no_lot_context"]
s = clf.predict_proba(np.hstack([P, F]))[:, 1]; t = json.load(open(f"{ROOT}/reports/second_stage.json"))["checker_no_lot_context"]["threshold"]
def out(pred_def):
    miss = (y > 0) & ~pred_def; fa = (y == 0) & pred_def
    return {"miss_rate": float(miss.sum() / (y > 0).sum()), "false_alarm_rate": float(fa.sum() / (y == 0).sum()),
            "miss_rate_by_class": {CLASSES[j]: round(float(miss[y == j].mean()), 3) for j in range(1, 9)}}
res = {"n": int(len(y)), "cnn_only": out((1 - P[:, 0]) >= c["no_review"]["defect_threshold"]), "checker_no_lot_context": out(s >= t)}
json.dump(res, open(f"{ROOT}/reports/mixedwm38_stage2.json", "w"), indent=1); print(json.dumps(res, indent=1))
