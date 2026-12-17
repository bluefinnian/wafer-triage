"""Item 2: options to cut defects that are auto-routed as "none", each with its cost in reviewer load.
Thresholds are chosen on VALIDATION lots for target miss rates, then the same thresholds are applied to TEST lots.
Option A ("none guard"): an auto "none" call goes to a human when P(any defect) >= t.
          (This is the same thing as a per-class confidence threshold on "none": conf(none) = 1 - P(any defect).)
Option B ("Scratch/Loc guard"): an auto "none" call goes to a human when P(Scratch) + P(Loc) >= t.
Baseline routing is unchanged otherwise (clean -> auto, novel or low confidence -> human)."""
import sys, json, os
import numpy as np
from wt_data import WaferData, CLASSES
from wt_infer import Triage
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PER_DAY = 5000
D = WaferData(); S = D.split(); tri = Triage(os.path.join(ROOT, "models", "final"))
iS, iL = CLASSES.index("Scratch"), CLASSES.index("Loc")

def load(part):
    idx = S[part]; y = D.y_all[idx]; P, nov = tri.score(np.asarray(D.maps[idx])); pred = P.argmax(1); conf = P.max(1)
    clean = D.n_fail[idx] == 0
    human0 = ~clean & ((nov > tri.nov_thr) | (conf < tri.auto_threshold))
    cand = ~human0 & ~clean & (pred == 0)          # auto "none" calls that a guard could pull back
    return dict(y=y, P=P, pred=pred, human0=human0, cand=cand, clean=clean)

def outcome(d, score, t):
    extra = d["cand"] & (score >= t); human = d["human0"] | extra; auto = ~human; y = d["y"]
    miss = (y > 0) & auto & (d["pred"] == 0)
    return {"threshold": float(t), "human_share": float(human.mean()), "extra_reviews_share": float(extra.mean()),
            "extra_reviews_per_day": round(float(extra.mean()) * PER_DAY), "human_per_day": round(float(human.mean()) * PER_DAY),
            "misses": int(miss.sum()), "miss_rate": float(miss.sum() / (y > 0).sum()),
            "extra_reviews_that_are_defects": float(((y > 0) & extra).sum() / max(extra.sum(), 1)),
            "misses_by_class": {CLASSES[k]: int((miss & (y == k)).sum()) for k in range(1, 9) if (miss & (y == k)).any()}}

V, T = load("validation"), load("test")
res = {"defects": {"val": int((V["y"] > 0).sum()), "test": int((T["y"] > 0).sum())}, "maps": {"val": len(V["y"]), "test": len(T["y"])},
       "baseline": {"val": outcome(V, np.zeros(len(V["y"])), 2.0), "test": outcome(T, np.zeros(len(T["y"])), 2.0)}, "options": {}}
for name, f in [("A_none_guard", lambda d: 1 - d["P"][:, 0]), ("B_scratch_loc_guard", lambda d: d["P"][:, iS] + d["P"][:, iL])]:
    sv, st = f(V), f(T); rows = []
    cv = np.sort(np.unique(sv[V["cand"]]))[::-1]
    for target in [0.020, 0.015, 0.010, 0.0075, 0.005]:
        # loosest threshold whose validation miss rate is <= target
        t = None
        for c in cv:
            if outcome(V, sv, c)["miss_rate"] <= target: t = c; break
        if t is None: continue
        rows.append({"target_val_miss_rate": target, "val": outcome(V, sv, t), "test": outcome(T, st, t)})
    res["options"][name] = rows
json.dump(res, open(sys.argv[1], "w"), indent=1)
for k, rows in res["options"].items():
    print(k)
    for r in rows: print(r["target_val_miss_rate"], r["val"]["threshold"], "| test misses", r["test"]["misses"], r["test"]["miss_rate"], "extra/day", r["test"]["extra_reviews_per_day"], "human share", r["test"]["human_share"], r["test"]["misses_by_class"])
print("baseline", res["baseline"]["test"])
print("baseline val", res["baseline"]["val"]["misses"], res["baseline"]["val"]["miss_rate"])
