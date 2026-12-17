"""Routing outcome on the held-out TEST lots, with every rule of wt_infer.Triage applied.
(All test maps are of labelled products, so the unknown-product rule never fires here; see novelty_gate.json.)"""
import sys, json, os
import numpy as np
from wt_data import WaferData, CLASSES
from wt_infer import Triage
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = WaferData(); S = D.split(); te = S["test"]; y = D.y_all[te]
tri = Triage(os.path.join(ROOT, "models", "final"))
m32 = np.asarray(D.maps[te]); P, nov = tri.score(m32); pred = P.argmax(1); conf = P.max(1)
clean = D.n_fail[te] == 0
human = ~clean & ((nov > tri.nov_thr) | (conf < tri.auto_threshold))
auto = ~human
ok = (pred == y)
res = {"n": int(len(te)), "auto_share": float(auto.mean()), "human_share": float(human.mean()),
       "auto_accuracy": float(ok[auto & ~clean].mean()),
       "human_reasons": {"novel": int((~clean & (nov > tri.nov_thr)).sum()), "low_conf_only": int((~clean & (nov <= tri.nov_thr) & (conf < tri.auto_threshold)).sum())},
       "true_defects": int((y > 0).sum()),
       "true_defects_auto_routed_as_none": int(((y > 0) & auto & (pred == 0)).sum()),
       "true_defects_auto_routed_wrong_defect": int(((y > 0) & auto & (pred > 0) & (pred != y)).sum()),
       "true_none_auto_routed_as_defect": int(((y == 0) & auto & (pred > 0)).sum()),
       "human_queue_accuracy": float(ok[human].mean()),
       "per_class_auto_share": {CLASSES[k]: float(auto[y == k].mean()) for k in range(9)}}
json.dump(res, open(sys.argv[1], "w"), indent=1); print(json.dumps(res, indent=1))
