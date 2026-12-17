"""Assets for the reviewer workspace.
1. models/final/similar_bank.npz: reference wafers with confirmed labels for the "similar past wafers" panel:
   2,400 WM-811K training maps (1,600 defects spread over the 8 types, 800 none) and 2,400 MixedWM38 training maps,
   stored at 52x52 with their multi-label-model embeddings (64-d).
2. app/demo_review.npz: a demo batch named lot__wafer: 3 WM-811K test lots (native resolution) and 30 MixedWM38 test
   maps as one demo lot. Truth for the demo goes to app/demo_review_truth.json (for checking the reviewer flow only)."""
import os, json, numpy as np, torch
from ml_data import build, LABELS, resize
from wt_data import WaferData, to_tensor, CLASSES
from wt_model import Classifier
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); rng = np.random.default_rng(20261217)
R = build(); D = WaferData(); Sp = D.split()
m = Classifier(8); m.load_state_dict(torch.load(f"{ROOT}/models/final/multilabel.pt", weights_only=True)); m.eval()
def emb(X):
    with torch.no_grad(): return torch.cat([m.embed(to_tensor(X[i:i + 2048])) for i in range(0, len(X), 2048)]).numpy()
Yw = R["wm_train_Y"]; isdef = Yw.any(1)
pick = list(rng.choice(np.flatnonzero(~isdef), 800, replace=False))
for j in range(8):
    c = np.flatnonzero(Yw[:, j]); pick += list(rng.choice(c, min(200, len(c)), replace=False))
pick = np.array(pick); pm = rng.choice(len(R["mwm_train_X"]), 2400, replace=False)
X = np.concatenate([R["wm_train_X"][pick], R["mwm_train_X"][pm]]); Y = np.concatenate([Yw[pick], R["mwm_train_Y"][pm]])
src = np.array(["WM-811K"] * len(pick) + ["MixedWM38"] * len(pm))
np.savez_compressed(f"{ROOT}/models/final/similar_bank.npz", X=X.astype(np.uint8), Y=Y.astype(np.uint8), E=emb(X).astype(np.float32), source=src, labels=np.array(LABELS))
# demo batch
ix = np.load(f"{ROOT}/data/native/labeled_index_nolot.npz"); B = np.memmap(f"{ROOT}/data/native/labeled_maps.bin", dtype=np.uint8, mode="r")
O, H, W = ix["offset"], ix["height"], ix["width"]; pos = {r: k for k, r in enumerate(ix["row"])}
te = Sp["test"]; lots = D.lot[te]; y = D.y_all[te]
ul = [l for l in np.unique(lots) if 18 <= (lots == l).sum() <= 25 and len(set(y[lots == l]) - {0}) >= 2]
chosen = list(rng.choice(ul, 3, replace=False)); maps, truth = {}, {}
for li, l in enumerate(chosen):
    for wi, r in enumerate(te[lots == l]):
        k = pos[r]; key = f"LOT{li + 1}-{l[:6]}__w{wi + 1:02d}"
        maps[key] = np.asarray(B[O[k]:O[k] + H[k] * W[k]]).reshape(H[k], W[k]); truth[key] = [CLASSES[D.y_all[r]]] if D.y_all[r] > 0 else []
for wi, i in enumerate(rng.choice(len(R["mwm_test_X"]), 30, replace=False)):
    key = f"MIXED-demo__w{wi + 1:02d}"; maps[key] = R["mwm_test_X"][i]; truth[key] = [LABELS[j] for j in np.flatnonzero(R["mwm_test_Y"][i])]
np.savez_compressed(f"{ROOT}/app/demo_review.npz", **maps); json.dump(truth, open(f"{ROOT}/app/demo_review_truth.json", "w"), indent=0)
print(len(X), "bank;", len(maps), "demo maps in lots", chosen)
