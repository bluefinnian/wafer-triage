"""How often does the row-stripe rule fire on labelled maps, and on all maps by product? (False-positive check.)"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wm import WM
def row_stripe_gap(m):
    w = (m > 0).sum(1); f = (m == 2).sum(1); r = np.flatnonzero(w > 0)
    if len(r) < 8: return 0.0
    fr = f[r] / w[r]; best = 0.0
    for ph in range(4):
        a = ((r + ph) % 4) < 2
        if a.all() or (~a).all(): continue
        best = max(best, float(fr[a].mean() - fr[~a].mean()))
    return best
d = WM("data"); part = sys.argv[1]
idx = np.flatnonzero(d.label != "") if part == "labelled" else np.random.default_rng(5).choice(len(d.label), 60000, replace=False)
g = np.array([row_stripe_gap(d.map(i)) for i in idx]); hit = g >= 0.4
res = {"part": part, "maps": int(len(idx)), "fired": int(hit.sum())}
u, c = np.unique(d.label[idx][hit], return_counts=True); res["fired_by_label"] = {(k or "unlabelled"): int(v) for k, v in zip(u, c)}
sh = ["%dx%d" % (a, b) for a, b in zip(d.height[idx][hit], d.width[idx][hit])]
u, c = np.unique(sh, return_counts=True); res["fired_by_grid"] = dict(sorted(((k, int(v)) for k, v in zip(u, c)), key=lambda x: -x[1])[:10])
json.dump(res, open("reports/native/stripe_fp_%s.json" % part, "w"), indent=1); print(json.dumps(res))
