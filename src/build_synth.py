"""Build the synthetic wafer-map sets from synth_wafer.Generator (each set has its own seed, so no map is shared).

  train       6,000 per class (none + 8 defects) + 12,000 mixtures of 2-4 types   -> may be used for training
  validation  1,000 per class + 2,000 mixtures                                   -> model selection when training on synthetic
  test        1,500 per class + 3,000 mixtures  (HELD OUT: never used for training, model selection or thresholds)
  stress      every defect + none on a grid of noise x pattern strength x wafer size (HELD OUT, for "where does it break")

Each set is saved as data/synth/<set>.npz with X32 (N,32,32), X52 (N,52,52) uint8 maps, Y (N,8) multi-hot labels
in synth_wafer.DEFECTS order (= wt_data.CLASSES[1:]), y9 (single-label class id, -1 for mixtures) and a JSON list of the
drawn parameters. The held-out files are written to data/synth_heldout/ so a training script that globs data/synth/
cannot pick them up by accident; the README there records their sha256."""
import argparse, hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_wafer import Generator, CLASSES, DEFECTS, resize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = {"train": (101, 6000, 12000), "validation": (202, 1000, 2000), "test": (9001, 1500, 3000)}
STRESS_NOISE = [0.003, 0.01, 0.03, 0.06, 0.10, 0.15, 0.20]
STRESS_FILL = [0.15, 0.25, 0.35, 0.5, 0.7, 1.0]
STRESS_GRID = [(20, 20), (32, 30), (48, 48), (80, 78)]


def pack(items):
    X32 = np.stack([resize(m, 32) for m, _, _ in items]).astype(np.uint8)
    X52 = np.stack([resize(m, 52) for m, _, _ in items]).astype(np.uint8)
    Y = np.zeros((len(items), 8), np.uint8); y9 = np.full(len(items), -1, np.int16)
    for i, (_, t, _) in enumerate(items):
        for c in t: Y[i, DEFECTS.index(c)] = 1
        if len(t) <= 1: y9[i] = CLASSES.index(t[0]) if t else 0
    params = [p for _, _, p in items]
    return dict(X32=X32, X52=X52, Y=Y, y9=y9, params=np.array(json.dumps(params)))


def build_set(name):
    seed, per_class, n_mixed = SETS[name]; g = Generator(seed=seed); items = []
    for c in CLASSES:
        for _ in range(per_class): items.append(g.wafer([] if c == "none" else [c]))
    for _ in range(n_mixed): items.append(g.wafer(g.random_types(p_mixed=1.0)))
    return pack(items)


def build_stress(reps=12):
    g = Generator(seed=9002); items = []
    for c in CLASSES:
        for nz in STRESS_NOISE:
            for fl in STRESS_FILL:
                for gr in STRESS_GRID:
                    for _ in range(reps): items.append(g.wafer([] if c == "none" else [c], grid=gr, noise=nz, contrast=fl))
    return pack(items)


def sha(path):
    h = hashlib.sha256(open(path, "rb").read()); return h.hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--sets", default="train,validation,test,stress"); a = ap.parse_args()
    os.makedirs(f"{ROOT}/data/synth", exist_ok=True); os.makedirs(f"{ROOT}/data/synth_heldout", exist_ok=True)
    manifest = {}
    for name in a.sets.split(","):
        d = build_stress() if name == "stress" else build_set(name)
        folder = "synth_heldout" if name in ("test", "stress") else "synth"
        path = f"{ROOT}/data/{folder}/{name}.npz"; np.savez_compressed(path, **d)
        manifest[name] = {"path": os.path.relpath(path, ROOT), "maps": int(len(d["Y"])), "sha256": sha(path),
                          "per_class_single": np.bincount(d["y9"][d["y9"] >= 0], minlength=9).tolist(),
                          "mixed": int((d["y9"] < 0).sum())}
        print(name, manifest[name], flush=True)
    old = {}
    mp = f"{ROOT}/reports/synth/manifest.json"; os.makedirs(os.path.dirname(mp), exist_ok=True)
    if os.path.exists(mp): old = json.load(open(mp))
    old.update(manifest); json.dump(old, open(mp, "w"), indent=1)
