"""What happens with no reviewers at all: every map is auto-routed. The only lever is how readily the model
calls 'defect' instead of 'none': call a defect when P(any defect) >= t (t chosen on validation lots).
Cost of a lower t: good wafers labelled as defects (false alarms)."""
import sys, json, os
import numpy as np
from wt_data import WaferData, CLASSES
from wt_infer import Triage
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = WaferData(); S = D.split(); tri = Triage(os.path.join(ROOT, "models", "final"))
def load(part):
    idx = S[part]; P, _ = tri.score(np.asarray(D.maps[idx])); return D.y_all[idx], P
def outcome(y, P, t):
    pd = 1 - P[:, 0]; isdef = pd >= t
    pred = np.where(isdef, 1 + P[:, 1:].argmax(1), 0)
    miss = (y > 0) & (pred == 0); fa = (y == 0) & (pred > 0)
    return {"t": float(t), "miss_rate": float(miss.sum() / (y > 0).sum()), "misses": int(miss.sum()),
            "false_alarm_rate_on_good": float(fa.sum() / (y == 0).sum()), "false_alarms": int(fa.sum()),
            "false_alarms_per_day_at_5000": round(float(fa.mean()) * 5000),
            "defect_type_right_when_caught": float((pred[(y > 0) & (pred > 0)] == y[(y > 0) & (pred > 0)]).mean()),
            "overall_accuracy": float((pred == y).mean())}
(yv, Pv), (yt, Pt) = load("validation"), load("test")
res = {"argmax_no_review": {"val": outcome(yv, Pv, 0.5), "test": outcome(yt, Pt, 0.5)}, "targets": []}
for target in [0.02, 0.015, 0.01]:
    ts = np.sort(np.unique(1 - Pv[:, 0]))[::-1]
    lo, hi = 0, len(ts) - 1
    while lo < hi:  # loosest t meeting target (miss rate falls as t falls)
        mid = (lo + hi) // 2
        if outcome(yv, Pv, ts[mid])["miss_rate"] <= target: hi = mid
        else: lo = mid + 1
    t = ts[lo]; res["targets"].append({"target": target, "val": outcome(yv, Pv, t), "test": outcome(yt, Pt, t)})
json.dump(res, open(sys.argv[1], "w"), indent=1); print(json.dumps(res, indent=1))
