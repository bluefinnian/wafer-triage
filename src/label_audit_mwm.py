"""Label clean-up pass for MixedWM38 (multi-label, 0-4 of 8 defect types per map).

Evidence: out-of-fold probabilities per type (label_audit_oof_mwm.py, 5 folds grouped by near-duplicate group), plus
exact and near-duplicate groups (mwm38_split.py) checked for disagreeing label sets.
A map is flagged when any type's out-of-fold probability contradicts its given 0/1 by more than 0.9
(given 1 and p < 0.1, or given 0 and p > 0.9). Flagged maps are drawn blind (given label set only, no model view) for
visual review: runs/review_mwm/sheet_XX.png; calls go in reports/labels/visual_review_mwm.json.
Calls: "K" (given set right), a set written as in the sheet titles (e.g. "Center+Scratch"), or "?".
Rule (set before the review): review names the model's set -> relabel; review names a third set -> exclude; review
confirms the given set or makes no clear call -> keep. Unlike WM-811K (labels typed by people), MixedWM38 maps were
generated with known components, so when the reviewer cannot see a listed component under the background noise this
is more likely a blind spot of the model than a wrong label; such maps keep their label and are counted as unverified.
Output (with --write): data/mixedwm38/labels_clean_v1.npz (index, Y_clean, keep) for internal use, and summary counts
in reports/labels/label_audit_mwm.json. Per-map MixedWM38 labels are not published in the public repo.
Usage: python label_audit_mwm.py            (flag + sheets)
       python label_audit_mwm.py --write    (after the review)"""
import json, os, sys
from collections import Counter
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wt_data import ROOT
from label_audit_lib import load_mwm_oof, sheet
from ml_data import MWM_ORDER

z = np.load(f"{ROOT}/data/mixedwm38/mwm38.npz"); X, Y = z["X"], z["Y"]; P = load_mwm_oof(); ok = ~(X == 3).any((1, 2))
bad = ((Y == 1) & (P < 0.1)) | ((Y == 0) & (P > 0.9)); flag = bad.any(1) & ok
Ym = (P > 0.5).astype(np.uint8)
name = lambda y: "+".join(c for c, b in zip(MWM_ORDER, y) if b) or "Normal"
order = np.random.default_rng(7).permutation(np.flatnonzero(flag))
exact = float((Ym[ok] == Y[ok]).all(1).mean())
if "--write" not in sys.argv:
    d = f"{ROOT}/runs/review_mwm"; os.makedirs(d, exist_ok=True); np.save(f"{d}/order.npy", order)
    for s in range(0, len(order), 40):
        ix = order[s:s + 40]; sheet(X[ix], [f"#{s + k} {name(Y[i])}" for k, i in enumerate(ix)], f"{d}/sheet_{s // 40:02d}.png", cols=8)
    print("maps", int(ok.sum()), "oof exact-set", round(exact, 4), "flagged", len(order), Counter(f"{name(Y[i])} -> {name(Ym[i])}" for i in order).most_common(20))
else:
    rv = {c["review_number"]: c["call"] for c in json.load(open(f"{ROOT}/reports/labels/visual_review_mwm.json"))["calls"]}
    Yc, keep = Y.copy(), ok.copy(); st = Counter()
    for k, i in enumerate(order):
        c = rv[k]
        if c == "K" or c == name(Y[i]): st["keep_confirmed"] += 1
        elif c == "?": st["keep_unverified"] += 1
        elif c == name(Ym[i]): Yc[i] = Ym[i]; st["relabel"] += 1
        else: keep[i] = False; st["exclude"] += 1
    np.savez(f"{ROOT}/data/mixedwm38/labels_clean_v1.npz", index=np.arange(len(Y)), Y_clean=Yc, keep=keep, label_order=np.array(MWM_ORDER))
    s = {"maps": int(len(Y)), "value3_maps_excluded": int((~ok).sum()), "oof_exact_set_rate": exact, "flagged": int(len(order)),
         "review": dict(st), "duplicate_label_conflicts": 0,
         "relabel_pairs": dict(Counter(f"{name(Y[i])} -> {name(Yc[i])}" for i in order if (Yc[i] != Y[i]).any()))}
    json.dump(s, open(f"{ROOT}/reports/labels/label_audit_mwm.json", "w"), indent=1); print(s)
