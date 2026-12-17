"""Calibration artefacts for the deployed model.
- Temperature from evaluation.json (fitted on validation lots).
- Auto-accept threshold: the lowest calibrated confidence t such that, on VALIDATION lots, maps with
  confidence >= t are >= 99% correct. Coverage and accuracy at t are then reported on TEST lots.
- Figure: reliability curve on test (before/after temperature scaling) and accuracy-vs-coverage.
Usage: calibrate_final.py MODEL_NAME MODEL_PT EVAL_DIR OUT_JSON FIG"""
import sys, json
import numpy as np
import torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from wt_data import WaferData, to_tensor
from wt_model import Classifier

name, mpt, ev, outj, fig_path = sys.argv[1:6]
E = json.load(open(ev + "/evaluation.json"))[name]; T = E["temperature"]
D = WaferData(); S = D.split(); torch.set_num_threads(4)
m = Classifier(); m.load_state_dict(torch.load(mpt, weights_only=True)); m.eval()
def P(rows):
    with torch.no_grad():
        return torch.cat([torch.softmax(m(to_tensor(D.maps[rows[i:i + 4096]])) / T, 1) for i in range(0, len(rows), 4096)]).numpy()
pv = P(S["validation"]); yv = D.y_all[S["validation"]]
z = np.load(ev + f"/test_outputs_{name}.npz"); yt = z["y"]
def sm(l): l = l - l.max(1, keepdims=True); e = np.exp(l); return e / e.sum(1, keepdims=True)
pt, pt_raw = sm(z["logits"] / T), sm(z["logits"])
cv, okv = pv.max(1), pv.argmax(1) == yv
order = np.argsort(-cv); acc_cum = np.cumsum(okv[order]) / np.arange(1, len(cv) + 1)
ok_idx = np.flatnonzero(acc_cum >= 0.99); t = float(cv[order][ok_idx.max()]) if len(ok_idx) else 1.0
ct, okt = pt.max(1), pt.argmax(1) == yt
res = {"temperature": T, "auto_accept_confidence": t,
       "auto_accept_accuracy_val": float(okv[cv >= t].mean()), "auto_accept_coverage_val": float((cv >= t).mean()),
       "auto_accept_accuracy_test": float(okt[ct >= t].mean()), "auto_accept_coverage_test": float((ct >= t).mean()),
       "human_queue_share_test": float((ct < t).mean()),
       "ece_test_raw": E["calibration_raw"]["ece"], "ece_test_scaled": E["calibration_scaled"]["ece"]}
# confidence bands on test: stated vs observed
bands = []
for lo, hi in [(0.5, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 0.99), (0.99, 1.0001)]:
    mk = (ct >= lo) & (ct < hi)
    if mk.sum(): bands.append({"band": "%.2f-%.2f" % (lo, min(hi, 1)), "n": int(mk.sum()), "mean_conf": float(ct[mk].mean()), "accuracy": float(okt[mk].mean())})
res["test_confidence_bands"] = bands
json.dump(res, open(outj, "w"), indent=1); print(json.dumps(res, indent=1))

fig, ax = plt.subplots(1, 2, figsize=(10, 4.3))
for key, lab, st in [("calibration_raw", "before scaling (ECE %.3f)" % E["calibration_raw"]["ece"], "o--"),
                     ("calibration_scaled", "after temperature scaling, T=%.2f (ECE %.3f)" % (T, E["calibration_scaled"]["ece"]), "s-")]:
    b = [x for x in E[key]["bins"] if x["n"] >= 20]
    ax[0].plot([x["conf"] for x in b], [x["acc"] for x in b], st, label=lab, ms=4)
ax[0].plot([0, 1], [0, 1], color="grey", lw=0.8, label="perfect calibration")
ax[0].set_xlabel("stated confidence (top class)"); ax[0].set_ylabel("observed accuracy"); ax[0].set_xlim(0.3, 1); ax[0].set_ylim(0.3, 1)
ax[0].set_title("Reliability on held-out test lots (bins with n >= 20)", fontsize=10); ax[0].legend(fontsize=8)
o = np.argsort(-ct); cov = np.arange(1, len(ct) + 1) / len(ct); acc = np.cumsum(okt[o]) / np.arange(1, len(ct) + 1)
ax[1].plot(cov, acc, color="#4a6fa5"); ax[1].axvline(res["auto_accept_coverage_test"], color="#c0392b", ls="--", lw=1)
ax[1].text(res["auto_accept_coverage_test"] - 0.02, acc.min() + 0.005, "auto-accept threshold\n%.1f%% of maps, %.1f%% correct" % (100 * res["auto_accept_coverage_test"], 100 * res["auto_accept_accuracy_test"]), fontsize=8, color="#c0392b", va="bottom", ha="right")
ax[1].set_xlabel("share of maps auto-accepted (most confident first)"); ax[1].set_ylabel("accuracy of auto-accepted maps")
ax[1].set_title("Accuracy vs. coverage, test lots", fontsize=10)
fig.tight_layout(); fig.savefig(fig_path, dpi=120)
