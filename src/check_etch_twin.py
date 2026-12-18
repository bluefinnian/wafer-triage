"""Check the NumPy etch scorer (src/etch_np.py + models/process/etch_np.npz) against sklearn.
Usage: python src/check_etch_twin.py <wafer_dir>   (refits the model exactly as export_model.py does)"""
import sys
from pathlib import Path
import numpy as np
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "process" / "wafer"), str(ROOT / "process"), str(ROOT / "src")]
from load import load
from train import MODELS, features
from etch_np import EtchModel, features as np_features

W = load(sys.argv[1]); y = np.array([r["y"] for r in W])
X = features(W)
clf = clone(MODELS["gradient_boosting"][1]).fit(X, y)
m = EtchModel(ROOT / "models/process/etch_np.npz", ROOT / "models/process/etch_meta.json")
p_np = m.proba(np.stack([np_features(r["series"]) for r in W])); p_sk = clf.predict_proba(X)[:, 1]
d = np.abs(p_np - p_sk).max(); flips = int(((p_np >= m.threshold) != (p_sk >= m.threshold)).sum())
print(f"max |p_numpy - p_sklearn| = {d:.2e}; decisions that differ: {flips}/{len(W)}")
demo = np.load(ROOT / "models/process/etch_demo.npz")
for d_ in m.meta["demo"]:
    p = m.proba(np_features(list(demo[d_["key"]]))[None])[0]
    assert abs(p - d_["model_score"]) < 1e-3, d_
print("demo wafers: scores match etch_meta.json")
if d > 1e-9 or flips:
    raise SystemExit("NumPy etch scorer does not match sklearn")
print("OK")
