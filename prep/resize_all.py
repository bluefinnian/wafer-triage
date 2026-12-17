"""Nearest-neighbour resize of every map to 32x32 (codes 0/1/2 preserved), written in chunk files
of <= 300 MB. Each map is read from the memmap one at a time.
Usage: resize_all.py DATA OUTDIR START STOP   (then concatenate the chunks into data/maps32.npy)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wm import WM
DATA, OUT, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
S = 32
d = WM(DATA); b = min(b, d.n)
os.makedirs(OUT, exist_ok=True)
out = np.lib.format.open_memmap(os.path.join(OUT, "maps32_%06d_%06d.npy" % (a, b)), mode="w+", dtype=np.uint8, shape=(b - a, S, S))
cache = {}
for i in range(a, b):
    h, w = int(d.height[i]), int(d.width[i])
    if (h, w) not in cache:
        cache[(h, w)] = (np.minimum((np.arange(S) + 0.5) * h / S, h - 1).astype(int), np.minimum((np.arange(S) + 0.5) * w / S, w - 1).astype(int))
    ri, ci = cache[(h, w)]
    out[i - a] = d.map(i)[np.ix_(ri, ci)]
out.flush(); print(a, b)
