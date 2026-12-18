"""SECOM data card. Usage: python process/secom/datacard.py <secom_dir> <out_dir>"""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from load import load

X, y, t = load(sys.argv[1])
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
ts = pd.Series(t)
nan_col = np.isnan(X).mean(0)
sd = np.nanstd(X, 0)
rows_nan = np.isnan(X).mean(1)
key = np.nan_to_num(X, nan=-9e99)
dup_rows = len(X) - len(np.unique(key, axis=0))
month = ts.dt.to_period("M").astype(str)
by_month = {m: dict(units=int((month == m).sum()), fails=int(y[month == m].sum()))
            for m in sorted(month.unique())}
gaps_h = np.diff(ts.values).astype("timedelta64[s]").astype(float) / 3600

card = dict(
    dataset="SECOM (UCI Machine Learning Repository id 179)",
    citation="McCann, M. & Johnston, A. (2008). SECOM [Dataset]. UCI Machine Learning Repository. "
             "https://doi.org/10.24432/C54305",
    licence="CC BY 4.0 (stated on the UCI dataset page)",
    what_a_row_is="one production entity (the source does not say wafer or lot) with 590 anonymised "
                  "process sensor / measurement values and an in-house line-test pass/fail",
    units=int(len(y)), features=int(X.shape[1]),
    features_note="UCI lists 591 attributes: the 590 columns in secom.data plus the label",
    fails=int(y.sum()), pass_=int((1 - y).sum()), fail_rate=round(float(y.mean()), 4),
    time_range=[str(ts.min()), str(ts.max())],
    timestamps_sorted=bool(ts.is_monotonic_increasing),
    duplicate_timestamps=int(ts.duplicated().sum()),
    median_gap_hours=round(float(np.median(gaps_h)), 2), max_gap_hours=round(float(gaps_h.max()), 1),
    by_month=by_month,
    missing_share_overall=round(float(np.isnan(X).mean()), 4),
    features_with_any_missing=int((nan_col > 0).sum()),
    features_over_50pct_missing=int((nan_col > 0.5).sum()),
    constant_features=int((sd == 0).sum()),
    max_missing_share_in_a_row=round(float(rows_nan.max()), 3),
    duplicate_rows=int(dup_rows),
    group_ids="none: no lot, wafer, tool or product ids. Splits are by time instead (train on "
              "earlier units, test on later ones); a shuffled split is reported as the leaked baseline.",
    caveats=[
        "Sensor names are anonymised, so results can rank features but not explain them physically.",
        "Fail rate moves a lot by month (22% in July, 3% in September), so a time split also tests drift.",
        "1,567 units and 104 fails: every test-set number has a wide interval.",
        "Not wafer maps: cannot be joined to WM-811K or MixedWM38 (different fab, no shared ids).",
    ],
)
(out / "datacard.json").write_text(json.dumps(card, indent=2))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
wk = ts.dt.to_period("W").dt.start_time
g = pd.DataFrame(dict(w=wk, y=y)).groupby("w").y.agg(["sum", "count"])
ax[0].bar(g.index, g["count"], width=5, color="#c9d3e0", label="units")
ax[0].bar(g.index, g["sum"], width=5, color="#c0392b", label="fails")
ax[0].set_title("SECOM units and fails per week"); ax[0].legend(frameon=False)
ax[0].tick_params(axis="x", rotation=30)
ax[1].hist(nan_col, bins=40, color="#5b7aa6")
ax[1].set_title("Missing share per sensor column"); ax[1].set_xlabel("share missing")
ax[1].set_ylabel("columns")
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(out / "datacard.png", dpi=130)
print(json.dumps({k: card[k] for k in ("units", "features", "fails", "time_range", "by_month")}, indent=1))
