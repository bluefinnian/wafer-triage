"""Data access for the 32x32 WM-811K maps (memory-mapped; batches are materialised one at a time)."""
import os
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]


class WaferData:
    def __init__(self, root=ROOT):
        d = os.path.join(root, "data")
        self.maps = np.load(os.path.join(d, "maps32.npy"), mmap_mode="r")       # (811457, 32, 32) uint8
        m = np.load(os.path.join(d, "all_meta.npz"))
        self.lot, self.label_str = m["lot"], m["label"]
        self.n_die, self.n_fail = m["n_die"], m["n_fail"]
        self.y_all = np.array([CLASSES.index(s) if s else -1 for s in self.label_str])
        li = np.load(os.path.join(d, "labeled_index.npz"))
        self.labeled_rows = li["row"]                                             # labelled position -> full row

    def split(self, name="grouped_by_lot"):
        """Full-array row ids for train/validation/test of a split in splits/<name>/."""
        out = {}
        for k in ["train", "validation", "test"]:
            pos = np.loadtxt(os.path.join(ROOT, "splits", name, k + ".txt"), dtype=int)
            out[k] = self.labeled_rows[pos]
        return out

    def unlabeled_rows_outside(self, rows_to_avoid):
        """Unlabelled maps whose lot is not shared with any row in rows_to_avoid (val/test lots)."""
        bad = np.unique(self.lot[rows_to_avoid])
        return np.flatnonzero((self.y_all < 0) & ~np.isin(self.lot, bad))


def to_tensor(maps_u8):
    """uint8 (B,32,32) codes 0/1/2 -> float (B,2,32,32): channel 0 = on-wafer, channel 1 = failing die."""
    a = np.asarray(maps_u8)
    x = np.stack([(a > 0), (a == 2)], axis=1).astype(np.float32)
    return torch.from_numpy(x)


def augment(x):
    """Random 90-degree rotation and flip (defect classes are rotation/flip invariant)."""
    k = np.random.randint(4)
    x = torch.rot90(x, k, dims=(2, 3))
    if np.random.rand() < 0.5:
        x = torch.flip(x, dims=(3,))
    return x
