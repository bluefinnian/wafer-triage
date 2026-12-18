"""Load the raw Olszewski "wafer" etch-sensor database (CMU, 2001).

Layout: wafer/{normal,abnormal}/<run>_<wafer>.<sensor> with two tab-separated
columns (sample index, value), plus <run>_<wafer>.ann holding "#FAULT=...".
Sensors: 6 RF forward power, 7 RF reflected power, 8 chamber pressure,
11 405 nm emission, 12 520 nm emission, 15 DC bias.
Published counts (Olszewski 2001): 1,194 wafers, 1,067 normal, 127 abnormal.
"""
from pathlib import Path

import numpy as np

SENSORS = ("6", "7", "8", "11", "12", "15")
SENSOR_NAMES = ("rf_forward", "rf_reflected", "pressure", "emission_405",
                "emission_520", "dc_bias")
N_NORMAL, N_ABNORMAL = 1067, 127


def _read(path):
    v = np.loadtxt(path, ndmin=2)
    return v[:, 1].astype(np.float32)


def load(root):
    """Return list of dicts: run, wafer, y (1=abnormal), fault, series (6 arrays)."""
    root = Path(root)
    out = []
    for cls, y in (("normal", 0), ("abnormal", 1)):
        for ann in sorted((root / cls).glob("*.ann")):
            stem = ann.name[:-4]
            run, waf = stem.split("_")
            fault = ann.read_text(errors="replace").splitlines()[0].replace("#FAULT=", "").strip()
            series = [_read(root / cls / f"{stem}.{s}") for s in SENSORS]
            out.append(dict(run=run, wafer=waf, y=y, fault=fault, series=series))
    n1 = sum(r["y"] for r in out)
    if len(out) - n1 != N_NORMAL or n1 != N_ABNORMAL:
        raise SystemExit(f"Wafer data differs from the published description: "
                         f"{len(out) - n1} normal, {n1} abnormal "
                         f"(expected {N_NORMAL}, {N_ABNORMAL})")
    return out
