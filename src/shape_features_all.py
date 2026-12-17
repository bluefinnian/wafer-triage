"""Shape features for all 172,950 labelled maps at native resolution -> data/native/shape_feats.npz (row ids = full-array rows)."""
import os, numpy as np, time
from multiprocessing import Pool
from wt_shape import features, NAMES
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); d = f"{ROOT}/data/native"
ix = np.load(f"{d}/labeled_index_nolot.npz"); B = np.memmap(f"{d}/labeled_maps.bin", dtype=np.uint8, mode="r")
O, H, W = ix["offset"], ix["height"], ix["width"]
def job(i): return features(np.asarray(B[O[i]:O[i] + H[i] * W[i]]).reshape(H[i], W[i]))
if __name__ == "__main__":
    t = time.time()
    with Pool(4) as p: F = np.stack(p.map(job, range(len(O)), chunksize=500))
    np.savez(f"{d}/shape_feats.npz", row=ix["row"], F=F, names=np.array(NAMES)); print(F.shape, time.time() - t)
