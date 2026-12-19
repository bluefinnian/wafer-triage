"""Synthetic training maps for faint defects: 2,500 single-type maps per defect class with pattern fill (share of
pattern dies that fail) drawn uniformly from 15% to 50%, plus 5,000 good wafers. Seed 303 (the held-out synthetic
test and stress sets use 9001 and 9002, so no map is shared). Everything else (grid, noise, edge exclusion, flats)
is drawn as in the normal synthetic train set. Writes data/synth/faint.npz in the build_synth.py format."""
import os, sys, hashlib, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_wafer import Generator, CLASSES
from build_synth import pack, ROOT

if __name__ == "__main__":
    g = Generator(seed=303); r = np.random.default_rng(303); items = []
    for c in CLASSES[1:]:
        for _ in range(2500): items.append(g.wafer([c], contrast=float(r.uniform(0.15, 0.5))))
    for _ in range(5000): items.append(g.wafer([]))
    d = pack(items); path = f"{ROOT}/data/synth/faint.npz"; np.savez_compressed(path, **d)
    mp = f"{ROOT}/reports/synth/manifest.json"; m = json.load(open(mp))
    m["faint_train"] = {"path": "data/synth/faint.npz", "maps": int(len(d["Y"])), "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
                        "per_class_single": np.bincount(d["y9"], minlength=9).tolist(), "fill_range": [0.15, 0.5], "seed": 303}
    json.dump(m, open(mp, "w"), indent=1); print(m["faint_train"])
