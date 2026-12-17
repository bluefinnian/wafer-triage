"""Which good wafers does the no-review rule flag, and why? Test lots, threshold from calibration.json."""
import json, os, numpy as np
from wt_data import WaferData, CLASSES
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = WaferData(); S = D.split(); P = np.load(f"{ROOT}/data/P_all.npy"); t = json.load(open(f"{ROOT}/models/final/calibration.json"))["no_review"]["defect_threshold"]
te = S["test"]; y = D.y_all[te]; p = P[te]; pd = 1 - p[:, 0]; flag = pd >= t
good = y == 0; fa = good & flag; ff = D.n_fail[te] / np.maximum(D.n_die[te], 1)
res = {"threshold": t, "good": int(good.sum()), "false_alarms": int(fa.sum())}
res["fa_by_predicted_class"] = {CLASSES[k]: int((fa & (1 + p[:, 1:].argmax(1) == k)).sum()) for k in range(1, 9)}
res["fail_fraction_quartiles"] = {"flagged_good": np.quantile(ff[fa], [.25, .5, .75]).round(3).tolist(),
                                  "unflagged_good": np.quantile(ff[good & ~flag], [.25, .5, .75]).round(3).tolist(),
                                  "true_defects": np.quantile(ff[y > 0], [.25, .5, .75]).round(3).tolist()}
res["p_any_defect_quartiles_flagged_good"] = np.quantile(pd[fa], [.25, .5, .75]).round(3).tolist()
res["p_any_defect_quartiles_true_defects"] = np.quantile(pd[y > 0], [.25, .5, .75]).round(3).tolist()
# lot context: does the lot contain labelled defects?
lots = D.lot[te]; lot_has_def = {}
for l, yy in zip(lots, y): lot_has_def[l] = lot_has_def.get(l, False) or yy > 0
ld = np.array([lot_has_def[l] for l in lots])
res["share_in_lots_with_a_labelled_defect"] = {"flagged_good": float(ld[fa].mean()), "unflagged_good": float(ld[good & ~flag].mean())}
# band of the score: how many false alarms are near the threshold
for lo, hi in [(t, .1), (.1, .3), (.3, .5), (.5, 1.01)]:
    res.setdefault("fa_by_p_any_defect_band", {})["%.3f-%.2f" % (lo, hi)] = int((fa & (pd >= lo) & (pd < hi)).sum())
json.dump(res, open(f"{ROOT}/reports/fa_diagnosis.json", "w"), indent=1); print(json.dumps(res, indent=1))
# picture: 24 flagged good wafers, high-score first half / random second half (native maps not here: 32x32 view)
rng = np.random.default_rng(0); idx = np.flatnonzero(fa)
hi_ = idx[np.argsort(-pd[idx])[:200]]; pick = np.r_[rng.choice(hi_, 8, replace=False), rng.choice(idx, 16, replace=False)]
cm = ListedColormap(["#f2f2f2", "#7fa7d9", "#c0392b"]); fig, ax = plt.subplots(3, 8, figsize=(14, 5.6))
for a, i in zip(ax.ravel(), pick):
    a.imshow(D.maps[te[i]], cmap=cm, vmin=0, vmax=2, interpolation="nearest"); a.set_xticks([]); a.set_yticks([])
    a.set_title("label none; model %s %.2f" % (CLASSES[1 + p[i, 1:].argmax()], pd[i]), fontsize=6)
fig.suptitle("Good wafers (label 'none') flagged as defects. Row 1: highest scores; rows 2-3: random", fontsize=9)
fig.tight_layout(); fig.savefig(f"{ROOT}/reports/fa_examples.png", dpi=110)
