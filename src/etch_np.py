"""NumPy-only scorer for the Wafer plasma-etch sensor model (no sklearn, no pickle), used by the
in-browser demo page. The model is a HistGradientBoostingClassifier trained by
process/wafer/export_model.py on the raw Olszewski (CMU, 2001) etch data and exported to
models/process/etch_np.npz; src/check_etch_twin.py checks this file matches sklearn.

Input per wafer: six sensor series in this order (any length >= 2, one value per sample):
rf_forward, rf_reflected, pressure, emission_405, emission_520, dc_bias.
"""
import json
import numpy as np

SENSOR_NAMES = ("rf_forward", "rf_reflected", "pressure", "emission_405", "emission_520", "dc_bias")
SENSOR_FILES = ("6", "7", "8", "11", "12", "15")   # file suffixes in the raw release
N_POINTS = 32


def features(series):
    """Same features as process/wafer/train.py: per sensor the series resampled to 32 points plus
    mean, std, min, max, first, last; then the series length (6 x 38 + 1 = 229)."""
    if len(series) != 6:
        raise ValueError("need 6 sensor series, got %d" % len(series))
    f = []
    for s in series:
        s = np.asarray(s, np.float32)
        if s.ndim != 1 or len(s) < 2:
            raise ValueError("each sensor series must be 1-D with at least 2 samples")
        grid = np.linspace(0, len(s) - 1, N_POINTS)
        f += list(np.interp(grid, np.arange(len(s)), s))
        f += [s.mean(), s.std(), s.min(), s.max(), s[0], s[-1]]
    f.append(len(series[0]))
    return np.asarray(f, np.float64)


def read_sensor_file(text):
    """Parse one raw-release sensor file: lines of '<index> <value>' (tab or space separated).
    A single column of values is accepted too."""
    vals = []
    for line in text.splitlines():
        parts = line.split()
        if parts:
            vals.append(float(parts[-1]))
    return np.asarray(vals, np.float32)


class EtchModel:
    def __init__(self, npz_path, meta_path):
        z = np.load(npz_path)
        self.z = {k: z[k] for k in z.files}
        self.meta = json.load(open(meta_path))
        self.threshold = float(self.meta["threshold"])

    def proba(self, X):
        z = self.z
        X = np.atleast_2d(np.asarray(X, np.float64))
        if X.shape[1] != int(z["n_features"]):
            raise ValueError("expected %d features" % int(z["n_features"]))
        raw = np.full(len(X), float(z["baseline"]))
        for root in z["tree_root"]:
            node = np.full(len(X), root)
            leaf = z["is_leaf"][node]
            while not leaf.all():
                i = np.flatnonzero(~leaf); nd = node[i]
                x = X[i, z["feature"][nd]]
                go_left = np.where(np.isnan(x), z["missing_left"][nd], x <= z["threshold"][nd])
                node[i] = np.where(go_left, z["left"][nd], z["right"][nd])
                leaf = z["is_leaf"][node]
            raw += z["value"][node]
        return 1 / (1 + np.exp(-raw))

    def score_wafer(self, series):
        p = float(self.proba(features(series)[None])[0])
        return p, p >= self.threshold
