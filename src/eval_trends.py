"""Validate the trend alerts on WM-811K: lots in file order stand in for time, one product (grid size) at a time.
Calls per wafer: the no-review rule (checker on CNN scores + shape features), type = CNN's top defect class.
1. Unmodified data: alerts per 100 lots (some may be real excursions in the data; examples are listed).
2. Simulated excursions: from a random lot on, SHARE of the next 3 lots' wafers get an extra Scratch call (a scratch
   problem on a tool). Measures how often and how fast the rule fires. Writes reports/trends_eval.json."""
import os, json, pickle, numpy as np, collections
from wt_data import WaferData, CLASSES
import trends
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); rng = np.random.default_rng(20261217)
D = WaferData(); P = np.load(f"{ROOT}/data/P_all.npy"); z = np.load(f"{ROOT}/data/native/shape_feats.npz")
rows = z["row"]; F = z["F"]; c = json.load(open(f"{ROOT}/models/final/calibration.json"))
ck = pickle.load(open(f"{ROOT}/models/final/checker.pkl", "rb"))
if "second_check" in c["no_review"]:   # final scores written by fit_second_check.py
    z2 = np.load(f"{ROOT}/data/second_check_scores.npz"); assert np.array_equal(z2["row"], rows); s = z2["score"] >= c["no_review"]["second_check"]["threshold"]
else: s = ck.predict_proba(np.hstack([P[rows], F]))[:, 1] >= c["no_review"]["checker"]["threshold"]
call = np.where(s, 1 + P[rows, 1:].argmax(1), 0)
meta = np.load(f"{ROOT}/data/all_meta.npz"); grid = np.char.add(np.char.add(meta["height"][rows].astype(str), "x"), meta["width"][rows].astype(str))
lots = D.lot[rows]; order = np.argsort(rows, kind="stable")
recs = [{"lot": lots[i], "wafer": str(rows[i]), "product": grid[i], "start_time": "%09d" % rows[i], "defect_types": CLASSES[call[i]] if call[i] else "none"} for i in order]
byp = collections.defaultdict(list)
for r in recs: byp[r["product"]].append(r)
prods = [p for p, rs in byp.items() if len({r["lot"] for r in rs}) >= 150]
sz = [len(ws) for p in prods for _, ws in trends._lots(byp[p])]
res = {"labelled_wafers_per_lot_quartiles": np.quantile(sz, [.25, .5, .75]).tolist(), "products": len(prods), "unmodified": {}, "injected": {}}
tot_lots = tot_alerts = 0; examples = []
for p in prods:
    rs = byp[p]; nl = len({r["lot"] for r in rs}); al = trends.scan(rs)
    steps = {a["step"] for a in al}; tot_lots += nl; tot_alerts += len(steps)
    examples += [dict(a, product=p) for a in al[:2]]
res["unmodified"] = {"lots": tot_lots, "lot_steps_with_an_alert": tot_alerts, "alerts_per_100_lots": 100 * tot_alerts / tot_lots,
                     "examples": [{k: (v if not isinstance(v, float) else round(v, 4)) for k, v in e.items() if k != "lots"} for e in examples[:8]]}
for share in [0.1, 0.2, 0.3, 0.5]:
    hit, delay, big = 0, [], []
    for trial in range(120):
        p = prods[trial % len(prods)]; rs = [dict(r) for r in byp[p]]; L = trends._lots(rs)
        start = int(rng.integers(25, len(L) - 4)); sizes = [len(L[j][1]) for j in range(start, start + 3)]
        for li in range(start, start + 3):
            for r in L[li][1]:
                if rng.random() < share: r["defect_types"] = "Scratch" if r["defect_types"] == "none" else r["defect_types"] + " + Scratch"
        flat = [r for _, ws in L for r in ws]; Lf = trends._lots(flat); found = None
        for i in range(start + 1, start + 4):
            if any(a["defect_type"] == "Scratch" for a in trends.check_group(Lf[:i], trends.CFG, len(trends.TYPES))): found = i - start; break
        if found: hit += 1; delay.append(found)
        big.append((min(sizes) >= 10, found is not None))
    res["injected"]["%d%%" % (100 * share)] = {"trials": 120, "detected_within_3_lots": hit / 120, "mean_lots_to_alert": float(np.mean(delay)) if delay else None,
        "detected_when_lots_have_10plus_wafers": float(np.mean([f for b_, f in big if b_])) if any(b_ for b_, _ in big) else None,
        "trials_with_10plus_wafer_lots": int(sum(b_ for b_, _ in big))}
json.dump(res, open(f"{ROOT}/reports/trends_eval.json", "w"), indent=1, default=str); print(json.dumps({k: v for k, v in res.items() if k != "unmodified"}, indent=1)); print({k: v for k, v in res["unmodified"].items() if k != "examples"})
