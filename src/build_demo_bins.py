"""Build app/demo_bins/*.stdf: the WM-811K lots of the reviewer demo batch as STDF files with SIMULATED bin codes,
so the bin view can be tried (WM-811K has pass/fail only). WM-811K wafers only, no MixedWM38.
Bins: failing dies in the wafer's pattern mostly get one bin that fits the labelled type (Scratch -> 7 Continuity,
Edge-Ring/Edge-Loc -> 5 Leakage, Center/Donut/Loc -> 6 Functional); Random/Near-full and scattered fails get a mix.
Bin names are in app/demo_product_config.json."""
import os, json, numpy as np
from fab_io import write_stdf
from bin_pattern import pattern_mask
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f"{ROOT}/app/demo_bins"; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261217)
z = np.load(f"{ROOT}/app/demo_review.npz"); truth = json.load(open(f"{ROOT}/app/demo_review_truth.json"))
TYPE_BIN = {"Scratch": 7, "Edge-Ring": 5, "Edge-Loc": 5, "Center": 6, "Donut": 6, "Loc": 6}
lots = {}
for k in z.files:
    if k.startswith("MIXED"): continue
    lots.setdefault(k.split("__")[0], []).append(k)
for li, (lot, keys) in enumerate(sorted(lots.items())):
    ws = []
    for k in keys:
        m = z[k].astype(np.uint8); b = np.where(m == 1, 1, 0).astype(np.int32)
        f = m == 2; pm = pattern_mask(m) & f; t = [x for x in truth.get(k, []) if x in TYPE_BIN]
        b[f] = rng.choice([5, 6, 8], size=int(f.sum()), p=[.3, .4, .3])
        if t:
            main = TYPE_BIN[t[0]]; n = int(pm.sum()); b[pm] = np.where(rng.random(n) < 0.85, main, rng.choice([5, 6, 8], size=n))
        ws.append((k.split("__")[1], m, b))
    write_stdf(f"{OUT}/{lot}.stdf", ws, lot=lot, product="DEMO-WM811K", tester="T%d (simulated)" % (li + 1), t0=1797500000 + 3600 * li)
    print(lot, len(ws))
