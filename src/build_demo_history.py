"""Build app/demo_history.sqlite: a small history store so the Trends page has something to show before a fab's own
data arrives. WM-811K only (no MixedWM38 maps or calls). Takes the 3 products (grid sizes) with the most labelled lots,
keeps their last 120 lots, and stores the tool's no-review call for every labelled wafer.
WM-811K has no testers or times, so both are SIMULATED and marked as such: lots get testers T1..T4 in turn and one
start time per lot, one hour apart, in file order. On top, a simulated scratch problem on tester T3: 30% of the wafers
in 3 consecutive T3 lots of the first product get an extra Scratch call, so the page shows what an alert looks like."""
import os, json, pickle, datetime, collections, numpy as np
from wt_data import WaferData, CLASSES
from results_store import Store
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f"{ROOT}/app/demo_history.sqlite"
rng = np.random.default_rng(20261217)
D = WaferData(); P = np.load(f"{ROOT}/data/P_all.npy"); z = np.load(f"{ROOT}/data/native/shape_feats.npz")
rows = z["row"]; F = z["F"]; c = json.load(open(f"{ROOT}/models/final/calibration.json"))
ck = pickle.load(open(f"{ROOT}/models/final/checker.pkl", "rb")); thr = c["no_review"]["checker"]["threshold"]
pd = ck.predict_proba(np.hstack([P[rows], F]))[:, 1]
if "second_check" in c["no_review"]:   # final scores written by fit_second_check.py
    z2 = np.load(f"{ROOT}/data/second_check_scores.npz"); assert np.array_equal(z2["row"], rows); pd, thr = z2["score"], c["no_review"]["second_check"]["threshold"]
call = np.where(pd >= thr, 1 + P[rows, 1:].argmax(1), 0)
meta = np.load(f"{ROOT}/data/all_meta.npz"); H = meta["height"][rows]; W = meta["width"][rows]; lots = D.lot[rows]
order = np.argsort(rows, kind="stable"); byp = collections.defaultdict(lambda: collections.OrderedDict())
for i in order: byp["%dx%d" % (H[i], W[i])].setdefault(str(lots[i]), []).append(i)
prods = sorted(byp, key=lambda p: -len(byp[p]))[:3]
t0 = datetime.datetime(2026, 6, 1, tzinfo=datetime.timezone.utc); recs = []; step = 0
for pi, p in enumerate(prods):
    L = list(byp[p].items())[-120:]
    t3 = [j for j in range(len(L)) if j % 4 == 2]; inj = set(t3[24:27]) if pi == 0 else set()
    for j, (lot, idx) in enumerate(L):
        st = (t0 + datetime.timedelta(hours=step)).isoformat(timespec="seconds"); step += 1
        for n, i in enumerate(idx):
            types = [CLASSES[call[i]]] if call[i] else []
            if j in inj and rng.random() < 0.3 and "Scratch" not in types: types.append("Scratch")
            dt = " + ".join(types) or "none"
            recs.append({"lot": lot, "wafer": str(n + 1), "product": "grid " + p, "tester": "T%d (simulated)" % (j % 4 + 1), "start_time": st,
                         "source": "WM-811K demo" + (" + simulated scratch" if j in inj else ""), "grid": p, "n_die": 0, "n_fail": 0,
                         "predicted": dt, "defect_types": dt, "reason": "", "p_any_defect": float(pd[i]), "novelty": None})
if os.path.exists(OUT): open(OUT, "wb").close(); os.remove(OUT)
Store(OUT).add(recs, "demo")
print(len(recs), "wafers", prods)
