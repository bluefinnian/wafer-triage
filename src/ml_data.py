"""Multi-label data at a common 52x52 grid: WM-811K labelled maps (native, nearest-neighbour resize; one label or none)
and MixedWM38 (native 52x52; 0-4 labels). Label order = WM-811K defect classes (CLASSES[1:]).
MixedWM38 maps containing the undocumented value 3 (105 maps) are left out."""
import os, numpy as np
from wt_data import WaferData, CLASSES
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); S = 52
LABELS = CLASSES[1:]
MWM_ORDER = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Scratch", "Random"]

def resize(m, s=S):
    h, w = m.shape
    ri = np.minimum((np.arange(s) + 0.5) * h / s, h - 1).astype(int); ci = np.minimum((np.arange(s) + 0.5) * w / s, w - 1).astype(int)
    return m[np.ix_(ri, ci)]

def build():
    out = f"{ROOT}/data/multilabel52.npz"
    if os.path.exists(out): return dict(np.load(out))
    D = WaferData(); Sp = D.split()
    ix = np.load(f"{ROOT}/data/native/labeled_index_nolot.npz"); B = np.memmap(f"{ROOT}/data/native/labeled_maps.bin", dtype=np.uint8, mode="r")
    O, H, W = ix["offset"], ix["height"], ix["width"]; pos = {r: k for k, r in enumerate(ix["row"])}
    def one(r):
        k = pos[r]; return resize(np.asarray(B[O[k]:O[k] + H[k] * W[k]]).reshape(H[k], W[k]))
    def wm(rows):
        M = np.stack([one(r) for r in rows])
        y = D.y_all[rows]; Yb = np.zeros((len(rows), 8), np.uint8); Yb[y > 0, y[y > 0] - 1] = 1
        return M.astype(np.uint8), Yb, rows
    z = np.load(f"{ROOT}/data/mixedwm38/mwm38.npz"); X, Y = z["X"], z["Y"]; sp = np.load(f"{ROOT}/data/mixedwm38/split.npz")
    perm = [MWM_ORDER.index(c) for c in LABELS]; Y = Y[:, perm]; ok = ~(X == 3).any((1, 2))
    res = {}
    for part in ["train", "validation", "test"]:
        M, Yb, rows = wm(Sp[part]); res[f"wm_{part}_X"], res[f"wm_{part}_Y"], res[f"wm_{part}_rows"] = M, Yb, rows
        r = sp[part][ok[sp[part]]]; res[f"mwm_{part}_X"], res[f"mwm_{part}_Y"], res[f"mwm_{part}_rows"] = X[r].astype(np.uint8), Y[r].astype(np.uint8), r
    np.savez(out, **res); return res

if __name__ == "__main__":
    r = build(); print({k: v.shape for k, v in r.items()})
