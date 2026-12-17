"""Integrated-gradients attribution on 5 correct and 5 wrong test predictions.

IG (64 steps, all-zero baseline = no wafer, no failures) for the predicted class, on both input channels.
For each map we report where the absolute attribution mass goes:
  shape_share   share on the on-wafer channel (wafer outline / shape, i.e. the product, not the defect)
  fail_share    share on the failing-die channel
  edge_share    share in the edge band (on-wafer cells with normalised radius > 0.85) or off-wafer
  edge_fail_frac share of the map's failing dies that lie in that band (what "looking at the defect" would give)
A model looking at the edge rather than the defect shows edge_share far above edge_fail_frac on non-edge classes.
Usage: attribution.py MODEL TEST_OUTPUTS_NPZ OUTDIR"""
import sys, os, json
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from wt_data import WaferData, to_tensor, CLASSES
from wt_model import Classifier

MODEL, OUTS, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
D = WaferData(); m = Classifier(); m.load_state_dict(torch.load(MODEL, weights_only=True)); m.eval()
z = np.load(OUTS); rows, y, lg = z["rows"], z["y"], z["logits"] / float(z["T"])
pred = lg.argmax(1)
rng = np.random.default_rng(5)
def pick(mask, k=5):
    # one per class where possible, so the 5 cover different patterns
    idx = np.flatnonzero(mask); out = []
    for c in rng.permutation(9):
        cand = idx[y[idx] == c]
        if len(cand) and len(out) < k: out.append(int(rng.choice(cand)))
    return out
sel = [("correct", i) for i in pick(pred == y)] + [("wrong", i) for i in pick(pred != y)]

def ig(x, target, steps=64):
    alphas = torch.linspace(0, 1, steps + 1)[1:].view(-1, 1, 1, 1)
    xs = (alphas * x).requires_grad_(True)
    out = m(xs)[:, target].sum(); g, = torch.autograd.grad(out, xs)
    return (x * g.mean(0, keepdim=True))[0].detach().numpy()

def radius(wafer):
    yy, xx = np.nonzero(wafer); cy, cx = yy.mean(), xx.mean()
    ry, rx = max(np.abs(yy - cy).max(), .5), max(np.abs(xx - cx).max(), .5)
    Y, X = np.mgrid[:32, :32]; return np.hypot((Y - cy) / ry, (X - cx) / rx)

res = []; fig, ax = plt.subplots(4, 5, figsize=(13, 11))
cmap = ListedColormap(["#f2f2f2", "#7fa7d9", "#c0392b"])
for j, (kind, i) in enumerate(sel):
    raw = np.asarray(D.maps[rows[i]]); x = to_tensor(raw[None])
    A = np.abs(ig(x, int(pred[i])))
    wafer, fail = raw > 0, raw == 2; r = radius(wafer); band = (r > 0.85) | ~wafer
    tot = A.sum(); Asp = A.sum(0)
    rec = {"kind": kind, "test_pos": int(i), "true": CLASSES[y[i]], "pred": CLASSES[pred[i]],
           "conf": float(np.exp(lg[i] - lg[i].max()).max() / np.exp(lg[i] - lg[i].max()).sum()),
           "shape_share": float(A[0].sum() / tot), "fail_share": float(A[1].sum() / tot),
           "edge_share": float(Asp[band].sum() / Asp.sum()), "edge_fail_frac": float((fail & band).sum() / max(fail.sum(), 1)),
           "on_failing_dies_share": float(Asp[fail].sum() / Asp.sum()), "failing_die_area_frac": float(fail.sum() / 1024)}
    res.append(rec)
    r0, c0 = (j // 5) * 2, j % 5
    ax[r0, c0].imshow(raw, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
    ax[r0, c0].set_title("%s: true %s\npred %s (%.2f)" % (kind, rec["true"], rec["pred"], rec["conf"]), fontsize=8)
    ax[r0 + 1, c0].imshow(Asp, cmap="magma", interpolation="nearest")
    ax[r0 + 1, c0].contour(wafer, levels=[0.5], colors="cyan", linewidths=0.6)
    ax[r0 + 1, c0].set_title("|IG|: edge %.0f%% (fails there %.0f%%)\nshape ch. %.0f%%" % (100 * rec["edge_share"], 100 * rec["edge_fail_frac"], 100 * rec["shape_share"]), fontsize=8)
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
fig.suptitle("Integrated gradients: rows 1-2 correct, rows 3-4 wrong. Cyan line = wafer outline", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "attribution.png"), dpi=110)
json.dump(res, open(os.path.join(OUT, "attribution.json"), "w"), indent=1)
for r_ in res: print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r_.items()})
