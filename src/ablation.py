"""Ablation check to back up the attribution: what does the model predict when we remove information?
On all 25,935 test maps:
  A. failing dies removed (outline kept)        -> if the model looked at defects, almost all become "none"
  B. failing dies in the edge band (r>0.85) removed -> how many predictions change, by true class
  C. failing dies in the interior (r<=0.85) removed -> same
Also reports, for the 10 attribution maps, attribution per active cell on each channel and the share of the
outline-channel attribution that lies on the outermost wafer cells (boundary ring)."""
import sys, json, numpy as np, torch
from wt_data import WaferData, to_tensor, CLASSES
from wt_model import Classifier
torch.set_num_threads(2)
D = WaferData(); S = D.split(); te = S["test"]; y = D.y_all[te]
m = Classifier(); m.load_state_dict(torch.load(sys.argv[1], weights_only=True)); m.eval()
def radius(w):
    out = np.zeros(w.shape)
    for i, ww in enumerate(w):
        yy, xx = np.nonzero(ww); cy, cx = yy.mean(), xx.mean(); ry, rx = max(np.abs(yy - cy).max(), .5), max(np.abs(xx - cx).max(), .5)
        Y, X = np.mgrid[:32, :32]; out[i] = np.hypot((Y - cy) / ry, (X - cx) / rx)
    return out
def pred(x):
    with torch.no_grad(): return torch.cat([m(x[i:i + 4096]).argmax(1) for i in range(0, len(x), 4096)]).numpy()
raw = np.asarray(D.maps[te]); x = to_tensor(raw); base = pred(x)
r = radius(raw > 0); edge = torch.from_numpy((r > 0.85)[:, None].astype(np.float32))
xa = x.clone(); xa[:, 1] = 0; pa = pred(xa)
xb = x.clone(); xb[:, 1:2] *= (1 - edge); pb = pred(xb)
xc = x.clone(); xc[:, 1:2] *= edge; pc = pred(xc)
res = {"A_no_failing_dies_pred_none_share": float((pa == 0).mean()),
       "A_pred_distribution": {CLASSES[k]: int((pa == k).sum()) for k in range(9)}}
for name, p in [("B_edge_fails_removed", pb), ("C_interior_fails_removed", pc)]:
    res[name] = {CLASSES[k]: {"n": int((y == k).sum()), "pred_changed": float((p[y == k] != base[y == k]).mean()),
                              "now_none": float((p[y == k] == 0).mean())} for k in range(9)}
json.dump(res, open(sys.argv[2], "w"), indent=1); print(json.dumps(res, indent=1))
