"""Sensitivity levels for per-product settings: the second-stage checker's threshold for a chosen defect-miss rate.
Reads the out-of-fold checker scores on WM-811K VALIDATION lots and the shipped checker's scores on TEST lots that
adopt_best.py saved (data/checker_oof.npz); thresholds come from validation, test only reports what each gives.
The default level is the shipped threshold. Writes models/final/sensitivity.json (read by product_config.py)."""
import json, os, numpy as np
from checker_fit import threshold
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
z = np.load(f"{ROOT}/data/checker_oof.npz"); oof, dv, st, dt = z["oof"], z["dv"], z["st"], z["dt"]
c = json.load(open(f"{ROOT}/models/final/calibration.json")); levels = {}
for name, target in [("strict", 0.005), ("default", 0.01), ("relaxed", 0.02), ("lenient", 0.05)]:
    t = c["no_review"]["checker"]["threshold"] if name == "default" else threshold(oof, dv, target)
    levels[name] = {"target_miss_rate": target, "checker_threshold": t, "test_miss_rate": round(float((dt & (st < t)).sum() / dt.sum()), 4),
                    "test_false_alarm_rate": round(float((~dt & (st >= t)).sum() / (~dt).sum()), 4)}
out = {"about": "Second-stage checker thresholds by target defect-miss rate, set on WM-811K validation lots; test_* are WM-811K test lots.", "levels": levels}
json.dump(out, open(f"{ROOT}/models/final/sensitivity.json", "w"), indent=1); print(json.dumps(levels, indent=1))
