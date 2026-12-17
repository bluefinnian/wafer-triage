"""Where does the shipped no-reviewer pipeline break? Runs the full deployed path (wt_infer_np.Triage, no_review=True:
CNN + second-stage checker on full-resolution shape features + multi-label type model) on the native-resolution
maps of the held-out synthetic test set and stress grid. The maps are regenerated from their seeds (build_synth), so
they are identical to data/synth_heldout/*.npz but at native size, as the checker needs.

The "unknown product" and "unverified" rules only add a label; the call underneath (defect_types) is what is scored:
  detected   = a defect map gets any defect call (for "none" maps: not flagged)
  types_right = the set of types named equals the true set
Writes reports/synth/pipeline_eval.json and reports/synth/where_it_breaks.png."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_wafer import Generator, CLASSES, DEFECTS
from build_synth import SETS, STRESS_NOISE, STRESS_FILL, STRESS_GRID
from wt_infer_np import Triage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def native(name):
    if name == "stress":
        g = Generator(seed=9002); out = []
        for c in CLASSES:
            for nz in STRESS_NOISE:
                for fl in STRESS_FILL:
                    for gr in STRESS_GRID:
                        for _ in range(12): out.append(g.wafer([] if c == "none" else [c], grid=gr, noise=nz, contrast=fl))
        return out
    seed, per, nmix = SETS[name]; g = Generator(seed=seed); out = []
    for c in CLASSES:
        for _ in range(per): out.append(g.wafer([] if c == "none" else [c]))
    for _ in range(nmix): out.append(g.wafer(g.random_types(p_mixed=1.0)))
    return out


def run(tri, items, bs=500):
    calls = [None] * len(items)
    for i in range(0, len(items), bs):
        rows, _ = tri.triage([m for m, _, _ in items[i:i + bs]])
        for r in rows:
            t = r.get("defect_types") or r["predicted"]
            calls[i + r["index"]] = sorted([] if t in ("none", "clean") else t.split(" + "))
    return calls


if __name__ == "__main__":
    tri = Triage(os.path.join(ROOT, "models", "final"), no_review=True); res = {}
    for name in ["test", "stress"]:
        t = time.time(); items = native(name); calls = run(tri, items)
        truth = [lab for _, lab, _ in items]
        det = np.array([(len(c) > 0) == (len(l) > 0) for c, l in zip(calls, truth)]); exact = np.array([c == l for c, l in zip(calls, truth)])
        cls = np.array(["mixed" if len(l) > 1 else (l[0] if l else "none") for l in truth])
        per = {c: {"n": int((cls == c).sum()), "detected_or_clear": float(det[cls == c].mean()), "types_exact": float(exact[cls == c].mean())}
               for c in CLASSES + ["mixed"] if (cls == c).any()}
        r = {"maps": len(items), "seconds": round(time.time() - t, 1), "per_class": per,
             "defect_miss_rate": float(1 - det[cls != "none"].mean()), "false_alarm_rate_on_none": float(1 - det[cls == "none"].mean()),
             "types_exact_rate": float(exact.mean())}
        if name == "stress":
            cells = {}
            for (m, l, p), d, e in zip(items, det, exact):
                k = "|".join([l[0] if l else "none", str(p["noise"]), str(p["patterns"][l[0]]["fill"] if l else None), "%dx%d" % tuple(p["grid"])])
                c = cells.setdefault(k, [0, 0, 0]); c[0] += int(d); c[1] += int(e); c[2] += 1
            r["cells"] = {k: {"detected_or_clear": v[0] / v[2], "types_exact": v[1] / v[2], "n": v[2]} for k, v in cells.items()}
        res[name] = r; print(name, {k: v for k, v in r.items() if k != "cells"}, flush=True)
    os.makedirs(f"{ROOT}/reports/synth", exist_ok=True)
    json.dump(res, open(f"{ROOT}/reports/synth/pipeline_eval.json", "w"), indent=1)
