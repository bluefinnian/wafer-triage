"""Does the no-review second-stage checker (trained on WM-811K single-label data) still catch wafers with 2-4
overlapping defects? MixedWM38 test split, all maps without the value 3."""
import os, json, pickle, numpy as np, torch
from ml_data import build
from wt_infer import resize32
from wt_data import to_tensor
from wt_model import Classifier
from wt_shape import features
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); torch.set_num_threads(2)
R = build(); X, Y = R["mwm_test_X"], R["mwm_test_Y"]; n = Y.sum(1)
c = json.load(open(f"{ROOT}/models/final/calibration.json"))
m = Classifier(); m.load_state_dict(torch.load(f"{ROOT}/models/final/model.pt", weights_only=True)); m.eval()
with torch.no_grad(): P = torch.softmax(m(to_tensor(np.stack([resize32(x) for x in X]))) / c["temperature"], 1).numpy()
F = np.stack([features(x) for x in X]); ck = pickle.load(open(f"{ROOT}/models/final/checker.pkl", "rb"))
s = ck.predict_proba(np.hstack([P, F]))[:, 1] >= c["no_review"]["checker"]["threshold"]
res = {"called_defect_share_by_n_defects": {int(k): round(float(s[n == k].mean()), 4) for k in range(5)}, "maps_by_n_defects": {int(k): int((n == k).sum()) for k in range(5)}}
json.dump(res, open(f"{ROOT}/reports/checker_on_mixed.json", "w"), indent=1); print(res)
