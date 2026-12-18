"""Data card for the raw Olszewski wafer etch-sensor database.

Usage: python process/wafer/datacard.py <wafer_dir> <out_dir>
"""
import collections, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from load import load, SENSOR_NAMES

W = load(sys.argv[1])
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
y = np.array([r["y"] for r in W])
L = np.array([len(r["series"][0]) for r in W])
runs = collections.defaultdict(lambda: [0, 0])
for r in W:
    runs[r["run"]][r["y"]] += 1
faults = collections.Counter(r["fault"] for r in W if r["y"])
stats = {}
for k, name in enumerate(SENSOR_NAMES):
    allv = np.concatenate([r["series"][k] for r in W])
    stats[name] = dict(min=round(float(allv.min()), 3), max=round(float(allv.max()), 3),
                       mean=round(float(allv.mean()), 3))

card = dict(
    dataset="Olszewski wafer etch-sensor database (raw release, Carnegie Mellon University)",
    citation="Olszewski, R. T. (2001). Generalized Feature Extraction for Structural Pattern "
             "Recognition in Time-Series Data. PhD thesis, Carnegie Mellon University.",
    licence="None stated in the raw release's README. CC BY 4.0 copies exist only for the cut-down "
            "UCR univariate version (Zenodo 11198387). Finn chose on 2026-12-18 to use the raw "
            "release anyway; the raw files are not redistributed in this repository.",
    what_a_row_is="one wafer passing through a plasma etch chamber: 6 sensor time series sampled "
                  "during the etch, labelled normal or abnormal by the fab",
    wafers=int(len(y)), normal=int((y == 0).sum()), abnormal=int(y.sum()),
    abnormal_rate=round(float(y.mean()), 4),
    sensors=list(SENSOR_NAMES),
    series_length=dict(min=int(L.min()), median=int(np.median(L)), max=int(L.max()),
                       same_length_across_sensors_of_a_wafer=True),
    length_by_class=dict(normal_median=int(np.median(L[y == 0])),
                         abnormal_median=int(np.median(L[y == 1]))),
    runs=len(runs),
    runs_normal_only=sum(1 for v in runs.values() if not v[1]),
    runs_abnormal_only=sum(1 for v in runs.values() if not v[0]),
    runs_mixed=sum(1 for v in runs.values() if v[0] and v[1]),
    abnormal_fault_notes=dict(faults.most_common()),
    sensor_value_ranges=stats,
    missing_values=0,
    group_ids="run (batch) number from the file name. 22 of 104 runs hold only abnormal wafers, "
              "so run identity nearly gives the label away: splits are grouped by run; a shuffled "
              "split is reported as the leaked baseline.",
    caveats=[
        "Collected in the late 1990s on one etch tool type: old process, one fab.",
        "Many abnormal wafers are deliberately odd test wafers (e.g. 'Oxide dummy', 'Nitride', "
        "'Resist, no poly'), not ordinary in-process faults.",
        "No link to wafer maps or yield: it flags an odd etch, not a defect pattern.",
        "No timestamps, so drift over time cannot be tested.",
    ],
)
(out / "datacard.json").write_text(json.dumps(card, indent=2))

# Plot only class summaries (median and 10-90% band on a normalised time axis), never
# individual wafers' traces: the raw release has no licence, so no raw series is redistributed.
GRID = np.linspace(0, 1, 100)


def resampled(k, cls):
    return np.stack([np.interp(GRID, np.linspace(0, 1, len(r["series"][k])), r["series"][k])
                     for r, yy in zip(W, y) if yy == cls])


fig, axes = plt.subplots(2, 3, figsize=(11, 5.2), sharex=True)
for k, ax in enumerate(axes.ravel()):
    for cls, colour, label in ((0, "#5b7aa6", f"normal ({int((y == 0).sum())})"),
                               (1, "#c0392b", f"abnormal ({int(y.sum())})")):
        q10, q50, q90 = np.percentile(resampled(k, cls), [10, 50, 90], axis=0)
        ax.fill_between(GRID, q10, q90, color=colour, alpha=0.2, lw=0)
        ax.plot(GRID, q50, color=colour, lw=1.4, label=label)
    ax.set_title(SENSOR_NAMES[k], fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
axes[0, 0].legend(frameon=False, fontsize=8, title="median, 10-90% band", title_fontsize=8)
for ax in axes[1]:
    ax.set_xlabel("share of etch duration")
fig.tight_layout(); fig.savefig(out / "datacard.png", dpi=130)
print(json.dumps({k: card[k] for k in ("wafers", "normal", "abnormal", "series_length", "runs",
                                       "runs_abnormal_only", "length_by_class")}, indent=1))
