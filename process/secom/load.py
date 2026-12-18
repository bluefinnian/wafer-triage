"""Load the UCI SECOM files (McCann & Johnston 2008, CC BY 4.0, doi:10.24432/C54305).

secom.data: 1,567 rows x 590 space-separated numbers, NaN for missing.
secom_labels.data: one row per example: -1 (pass) or 1 (fail), then a quoted
"dd/mm/yyyy HH:MM:SS" timestamp. UCI lists "591 attributes": the 590 sensor
columns plus the label.
"""
from pathlib import Path

import numpy as np
import pandas as pd

N_ROWS, N_FEATS, N_FAILS = 1567, 590, 104


def load(data_dir):
    d = Path(data_dir)
    X = np.loadtxt(d / "secom.data")  # 'NaN' parses as nan
    lab = pd.read_csv(d / "secom_labels.data", sep=" ", header=None,
                      names=["y", "t"], quotechar='"')
    y = (lab["y"].to_numpy() == 1).astype(np.int8)  # 1 = fail
    t = pd.to_datetime(lab["t"], format="%d/%m/%Y %H:%M:%S").to_numpy()
    if X.shape != (N_ROWS, N_FEATS) or len(y) != N_ROWS or y.sum() != N_FAILS:
        raise SystemExit(f"SECOM differs from the published description: X {X.shape}, "
                         f"{len(y)} labels, {int(y.sum())} fails "
                         f"(expected ({N_ROWS}, {N_FEATS}), {N_ROWS}, {N_FAILS})")
    return X, y, t
