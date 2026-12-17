"""Shared access to the converted WM-811K arrays (memory-mapped, read-only)."""
import os
import numpy as np

CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]

class WM:
    def __init__(self, data_dir):
        ix = np.load(os.path.join(data_dir, "index.npz"))
        m = np.load(os.path.join(data_dir, "meta.npz"))
        self.offset, self.height, self.width = ix["offset"], ix["height"].astype(np.int64), ix["width"].astype(np.int64)
        self.die_size, self.wafer_index = ix["die_size"], ix["wafer_index"]
        self.lot, self.label, self.split_tag = m["lot"], m["label"], m["split_tag"]
        self.maps = np.memmap(os.path.join(data_dir, "maps.bin"), dtype=np.uint8, mode="r")
        self.n = len(self.offset)
    def map(self, i):
        o, h, w = self.offset[i], self.height[i], self.width[i]
        return np.asarray(self.maps[o:o + h * w]).reshape(h, w)
    def labeled_idx(self):
        return np.flatnonzero(self.label != "")
