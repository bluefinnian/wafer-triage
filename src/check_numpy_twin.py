"""Check the NumPy twin against PyTorch on the demo batch. Usage: python check_numpy_twin.py"""
import json, os, sys
import numpy as np
import wt_infer, wt_infer_np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
z = np.load(os.path.join(ROOT, "app", "demo_batch.npz"), allow_pickle=False)
maps = [z[k] for k in z.files]
md = os.path.join(ROOT, "models", "final")
ok, out = True, {}
for no_review in (False, True):
    a, _ = wt_infer.Triage(md, no_review=no_review).triage(maps)
    b, _ = wt_infer_np.Triage(md, no_review=no_review).triage(maps)
    a, b = sorted(a, key=lambda r: r["index"]), sorted(b, key=lambda r: r["index"])
    res = {"maps": len(a),
           "same_route": sum(x["route"] == y["route"] for x, y in zip(a, b)),
           "same_reason": sum(x["reason"] == y["reason"] for x, y in zip(a, b)),
           "same_prediction": sum(x["predicted"] == y["predicted"] for x, y in zip(a, b)),
           "max_abs_conf_diff": max(abs(x["confidence"] - y["confidence"]) for x, y in zip(a, b)),
           "max_abs_p_defect_diff": max(abs(x["p_any_defect"] - y["p_any_defect"]) for x, y in zip(a, b)),
           "max_abs_novelty_diff": max(abs(x["novelty"] - y["novelty"]) for x, y in zip(a, b)),
           "routed_to_human": sum(x["route"] == "human" for x in a),
           "called_defect": sum(x["predicted"] not in ("none", "clean") for x in a)}
    out["no_review" if no_review else "review"] = res
    ok &= res["same_route"] == res["same_prediction"] == res["same_reason"] == len(a)
print(json.dumps(out, indent=1))
sys.exit(0 if ok else 1)
