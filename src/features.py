"""Ten hand-written features per labelled wafer map. Maps are read one at a time from a memmap.

Geometry: die positions are the cells with value 1 or 2. The wafer centre is their centroid.
Coordinates are normalised per axis by the die region's half-extent, so r = 1 at the wafer edge
even on non-square grids (die pitch differs by product).

 1 density        failing dies / all dies
 2 radial_mean    mean normalised radius of failing dies
 3 edge_frac      share of failing dies with r > 0.85
 4 cluster_count  log1p(number of 8-connected failing-die clusters with >= 5 dies)
 5 elongation     1 - sqrt(lambda_min / lambda_max) of the largest cluster's coordinate covariance
 --- five more ---
 6 largest_share  largest cluster size / failing dies (concentrated vs scattered)
 7 center_frac    share of failing dies with r < 0.30 (Center; low for Donut's hole)
 8 radial_std     std of failing-die radius (rings and donuts are radially narrow)
 9 angular_conc   mean resultant length of failing-die angles (one-sided Loc/Edge-Loc vs full Edge-Ring)
10 neighbour_lift share of a failing die's 8 neighbours (on-wafer) that also fail, minus density
                  (spatial clumping beyond chance; near 0 for Random)
"""
import sys
import numpy as np
from scipy import ndimage

IDX, MAPS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
z = np.load(IDX)
off, H, W = z["offset"], z["height"].astype(np.int64), z["width"].astype(np.int64)
mm = np.memmap(MAPS, dtype=np.uint8, mode="r")
N = len(off)
NAMES = ["density", "radial_mean", "edge_frac", "cluster_count", "elongation",
         "largest_share", "center_frac", "radial_std", "angular_conc", "neighbour_lift"]
X = np.zeros((N, 10), np.float64)
S8 = np.ones((3, 3), int)
K = np.ones((3, 3)); K[1, 1] = 0

for i in range(N):
    m = np.asarray(mm[off[i]:off[i] + H[i] * W[i]]).reshape(H[i], W[i])
    die = m > 0; fail = m == 2
    nd, nf = die.sum(), fail.sum()
    if nf == 0:
        continue
    yy, xx = np.nonzero(die)
    cy, cx = yy.mean(), xx.mean()
    ry = max(np.abs(yy - cy).max(), 0.5); rx = max(np.abs(xx - cx).max(), 0.5)
    fy, fx = np.nonzero(fail)
    dy, dx = (fy - cy) / ry, (fx - cx) / rx
    r = np.hypot(dy, dx)
    ang = np.arctan2(dy, dx)
    lab, nc = ndimage.label(fail, structure=S8)
    sizes = np.bincount(lab.ravel())[1:]
    big = sizes.argmax() + 1
    by, bx = np.nonzero(lab == big)
    if len(by) >= 3:
        ev = np.linalg.eigvalsh(np.cov(np.stack([by, bx]).astype(float)))
        elong = 1 - np.sqrt(max(ev[0], 0) / ev[1]) if ev[1] > 0 else 0.0
    else:
        elong = 0.0
    nb_fail = ndimage.convolve(fail.astype(np.int16), K, mode="constant")[fail]
    nb_die = ndimage.convolve(die.astype(np.int16), K, mode="constant")[fail]
    dens = nf / nd
    X[i] = [dens, r.mean(), (r > 0.85).mean(), np.log1p((sizes >= 5).sum()), elong,
            sizes.max() / nf, (r < 0.30).mean(), r.std(),
            np.hypot(np.cos(ang).mean(), np.sin(ang).mean()),
            (nb_fail / np.maximum(nb_die, 1)).mean() - dens]
    if i % 20000 == 0: print(i, flush=True)
np.savez(OUT, X=X, names=np.array(NAMES), label=z["label"], lot=z["lot"])
print("done", X.shape)
