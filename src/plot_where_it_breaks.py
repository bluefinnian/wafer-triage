"""Figure for the stress grid (reports/synth/pipeline_eval.json): for each defect type, the share of synthetic
wafers the shipped no-reviewer pipeline calls a defect, by background noise (x) and pattern strength (y, the share
of dies inside the pattern that fail), pooled over the four grid sizes; for "none", the share NOT flagged, by noise.
Writes reports/synth/where_it_breaks.png."""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_synth import STRESS_NOISE, STRESS_FILL, STRESS_GRID
from synth_wafer import DEFECTS
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cells = json.load(open(f"{ROOT}/reports/synth/pipeline_eval.json"))["stress"]["cells"]


def rate(cls, nz, fl, metric="detected_or_clear"):
    v = [cells["|".join([cls, str(nz), str(fl), "%dx%d" % g])] for g in STRESS_GRID]
    return sum(c[metric] * c["n"] for c in v) / sum(c["n"] for c in v)


fig, axes = plt.subplots(2, 5, figsize=(17, 7.2), constrained_layout=True)
for ax, cls in zip(axes.ravel(), DEFECTS + ["none"]):
    if cls == "none":
        r = [rate("none", nz, None) for nz in STRESS_NOISE]
        ax.bar(range(len(STRESS_NOISE)), r, color="#5b7db1"); ax.set_ylim(0, 1)
        ax.set_xticks(range(len(STRESS_NOISE)), [f"{n:.0%}" if n >= 0.01 else f"{n:.1%}" for n in STRESS_NOISE], fontsize=8)
        ax.set_title("none: share NOT flagged"); ax.set_xlabel("background fail rate")
        for i, v in enumerate(r): ax.text(i, v + 0.02, f"{v:.0%}", ha="center", fontsize=7)
        continue
    M = np.array([[rate(cls, nz, fl) for nz in STRESS_NOISE] for fl in STRESS_FILL])
    im = ax.imshow(M, origin="lower", cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]): ax.text(j, i, f"{M[i, j]:.0%}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(STRESS_NOISE)), [f"{n:.0%}" if n >= 0.01 else f"{n:.1%}" for n in STRESS_NOISE], fontsize=8)
    ax.set_yticks(range(len(STRESS_FILL)), [f"{f:.0%}" for f in STRESS_FILL], fontsize=8)
    ax.set_title(cls + ": share called a defect"); ax.set_xlabel("background fail rate"); ax.set_ylabel("pattern strength")
axes.ravel()[-1].axis("off")
axes.ravel()[-1].text(0, 0.5, "Pattern strength = share of the dies inside the\npattern that fail. Near-full and Random set their\nown fail rate, so their rows repeat one setting.\nGrid sizes: 20x20, 32x30, 48x48, 80x78 dies.", fontsize=9, va="center")
fig.colorbar(im, ax=axes, shrink=0.6, label="share of synthetic wafers")
fig.suptitle("Where the shipped no-reviewer pipeline breaks: held-out synthetic stress grid (48 wafers per cell, 4 grid sizes pooled)")
plt.savefig(f"{ROOT}/reports/synth/where_it_breaks.png", dpi=80)
