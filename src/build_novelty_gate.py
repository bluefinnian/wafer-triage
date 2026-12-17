"""Novelty gate for the triage tool: route a map to a human if it is unlike every labelled map,
whatever the model's confidence.

Reference: 20,000 labelled training maps (random, seed 0), CNN penultimate embedding averaged over 4
rotations, standardised with the training mean/sd. Score = mean distance to the 10 nearest reference maps.
Threshold = 99th percentile of the score on labelled VALIDATION maps.
Reports: test flag rate and accuracy inside/outside the gate; behaviour on unlabelled clean wafers
(0 failing dies); behaviour on maps of products that have no labelled maps at all.
Usage: build_novelty_gate.py MODEL_PT OUT_NPZ OUT_JSON"""
import sys, json
import numpy as np
import torch, torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
from wt_data import WaferData, to_tensor, CLASSES
from wt_model import Classifier
torch.set_num_threads(4)
MP, ON, OJ = sys.argv[1:4]
D = WaferData(); S = D.split(); rng = np.random.default_rng(0)
m = Classifier(); m.load_state_dict(torch.load(MP, weights_only=True)); m.eval()
T = json.load(open(MP.replace("model.pt", "calibration.json")))["temperature"]
def run(rows):
    E, P = [], []
    with torch.no_grad():
        for i in range(0, len(rows), 4096):
            x = to_tensor(D.maps[rows[i:i + 4096]])
            E.append(sum(m.embed(torch.rot90(x, k, (2, 3))) for k in range(4)) / 4); P.append(F.softmax(m(x) / T, 1))
    return torch.cat(E).numpy(), torch.cat(P).numpy()
ref = np.sort(rng.choice(S["train"], 20000, replace=False))
Er, _ = run(ref); mu, sd = Er.mean(0), Er.std(0) + 1e-6; Er = (Er - mu) / sd
nn_ = NearestNeighbors(n_neighbors=10).fit(Er)
def score(E): return nn_.kneighbors((E - mu) / sd)[0].mean(1)
Ev, _ = run(S["validation"]); thr = float(np.percentile(score(Ev), 99))
np.savez(ON, ref=Er.astype(np.float32), mu=mu, sd=sd, threshold=thr)
res = {"threshold": thr}
Et, Pt = run(S["test"]); st = score(Et); yt = D.y_all[S["test"]]; ok = Pt.argmax(1) == yt; fl = st > thr
res["test"] = {"flag_rate": float(fl.mean()), "acc_flagged": float(ok[fl].mean()), "acc_not_flagged": float(ok[~fl].mean()),
               "flagged_by_true_class": {CLASSES[k]: int((fl & (yt == k)).sum()) for k in range(9)}}
clean = rng.choice(np.flatnonzero((D.y_all < 0) & (D.n_fail == 0)), 20000, replace=False)
Ec, Pc = run(clean); sc = score(Ec)
res["unlabelled_clean_wafers"] = {"n": 20000, "pred": {CLASSES[k]: int((Pc.argmax(1) == k).sum()) for k in range(9)},
                                  "mean_conf": float(Pc.max(1).mean()), "flag_rate": float((sc > thr).mean()),
                                  "pred_defect_and_not_flagged_and_auto": None}
cal = json.load(open(MP.replace("model.pt", "calibration.json"))); ta = cal["auto_accept_confidence"]
res["unlabelled_clean_wafers"]["pred_defect_and_not_flagged_and_auto"] = float(((Pc.argmax(1) > 0) & (sc <= thr) & (Pc.max(1) >= ta)).mean())
lab_shapes = set(zip(D.maps.shape[:0], D.maps.shape[:0]))
meta = np.load(__import__("os").path.join(__import__("os").path.dirname(MP), "..", "..", "data", "all_meta.npz"))
h, w = meta["height"], meta["width"]; L = D.y_all >= 0
shp = h * 1000 + w; labelled_shapes = np.unique(shp[L])
unseen = np.flatnonzero(~L & ~np.isin(shp, labelled_shapes) & (D.n_fail > 0))
us = rng.choice(unseen, min(20000, len(unseen)), replace=False); Eu, Pu = run(us); su = score(Eu)
res["unlabelled_maps_of_products_never_labelled"] = {"n_total": int(len(unseen)), "n_scored": int(len(us)), "flag_rate": float((su > thr).mean()),
    "mean_conf": float(Pu.max(1).mean()), "share_conf_ge_auto": float((Pu.max(1) >= ta).mean()),
    "share_auto_and_not_flagged": float(((Pu.max(1) >= ta) & (su <= thr)).mean()),
    "pred": {CLASSES[k]: int((Pu.argmax(1) == k).sum()) for k in range(9)}}
json.dump(res, open(OJ, "w"), indent=1); print(json.dumps(res, indent=1))
