"""Stream LSWMD.pkl into memory-mapped arrays without building a DataFrame.

The pickle is untrusted, so find_class is an allowlist: only numpy array/dtype
reconstruction and inert stand-ins for the old pandas classes are resolved.
Each wafer map is written to maps.bin as soon as it is decoded and replaced by
a small placeholder, so the 811k maps are never held in memory together.

Outputs (in OUT):
  maps.bin      uint8, all maps back to back, C order
  index.npz     offset, height, width, die_size, wafer_index (per row)
  meta.npz      lot (str), label (str, '' if unlabeled), split_tag (str)
"""
import os, sys, pickle, json, time
import numpy as np

SRC, OUT = sys.argv[1], sys.argv[2]

class Stub:
    def __init__(self, *a, **k): self.args = a; self.state = None
    def __setstate__(self, s): self.state = s

class MapRef:
    __slots__ = ("i",)

class Sink:
    def __init__(self, path):
        self.f = open(path, "wb"); self.off = 0; self.offsets = []; self.shapes = []
    def put(self, arr):
        r = MapRef(); r.i = len(self.offsets)
        self.offsets.append(self.off); self.shapes.append(arr.shape)
        b = np.ascontiguousarray(arr).tobytes(); self.f.write(b); self.off += len(b)
        return r

sink = Sink(os.path.join(OUT, "maps.bin"))

class LazyArray:
    """Stand-in for numpy.core.multiarray._reconstruct(ndarray, (0,), b'b')."""
    def __init__(self, *a): self.value = None
    def __setstate__(self, st):
        _, shape, dtype, is_f, raw = st
        if isinstance(raw, (bytes, bytearray)):
            arr = np.frombuffer(raw, dtype=dtype).reshape(shape, order="F" if is_f else "C")
            if dtype == np.uint8 and arr.ndim == 2 and arr.size > 0:
                self.value = sink.put(arr)   # wafer map: spill to disk
                return
            self.value = arr.copy()
        else:  # object dtype: raw is a list
            out = np.empty(len(raw), dtype=object); out[:] = raw
            self.value = out.reshape(shape, order="F" if is_f else "C")

def reconstruct(cls, shape, dt): return LazyArray()
def new_index(cls, d): return ("index", d)
def scalar(dt, raw=None):
    return np.frombuffer(raw, dtype=dt)[0].item() if raw is not None else None

ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"): reconstruct,
    ("numpy", "ndarray"): "ndarray",
    ("numpy", "dtype"): np.dtype,
    ("numpy.core.multiarray", "scalar"): scalar,
    ("__builtin__", "slice"): slice,
    ("pandas.indexes.base", "_new_Index"): new_index,
}
STUBS = {("pandas.core.frame", "DataFrame"), ("pandas.core.internals", "BlockManager"),
         ("pandas.indexes.base", "Index"), ("pandas.indexes.range", "RangeIndex")}

class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED: return ALLOWED[(module, name)]
        if (module, name) in STUBS: return Stub
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")

t = time.time()
with open(SRC, "rb") as f:
    df = SafeUnpickler(f, encoding="bytes").load()
sink.f.close()
print("unpickled in %.0fs, maps written: %d, bytes: %d" % (time.time()-t, len(sink.offsets), sink.off), flush=True)

def val(x): return x.value if isinstance(x, LazyArray) else x
def dec(x): return x.decode("latin1") if isinstance(x, bytes) else x

state = {dec(k): v for k, v in df.state.items()}
bm = state["_data"]
axes, blk_vals, blk_items = bm.state[0], bm.state[1], bm.state[2]
cols = [dec(c) for c in val(axes[0][1][b"data"] if b"data" in axes[0][1] else axes[0][1]["data"])]
print("columns:", cols)
columns = {}
for vals, items in zip(blk_vals, blk_items):
    v = val(vals); its = [dec(c) for c in val(items[1][b"data"] if b"data" in items[1] else items[1]["data"])]
    for j, c in enumerate(its): columns[c] = v[j]
n = len(columns["waferMap"]); print("rows:", n)

wm = columns["waferMap"]
ref = np.full(n, -1, dtype=np.int64)
for r in range(n):
    x = val(wm[r])
    if isinstance(x, MapRef): ref[r] = x.i
offs = np.asarray(sink.offsets, dtype=np.int64); shp = np.asarray(sink.shapes, dtype=np.int32)
offset = np.where(ref >= 0, offs[np.maximum(ref, 0)], -1)
height = np.where(ref >= 0, shp[np.maximum(ref, 0), 0], 0)
width = np.where(ref >= 0, shp[np.maximum(ref, 0), 1], 0)

def lab(x):
    x = val(x)
    if isinstance(x, np.ndarray):
        if x.size == 0: return ""
        x = x.ravel()[0]
    return dec(x) if x is not None else ""

failure = np.array([lab(x) for x in columns["failureType"]])
split_tag = np.array([lab(x) for x in columns["trianTestLabel"]])
lot = np.array([dec(val(x)) for x in columns["lotName"]])
die = np.asarray(val(columns["dieSize"]), dtype=np.float64) if not isinstance(columns["dieSize"][0], LazyArray) else np.array([val(x) for x in columns["dieSize"]], dtype=np.float64)
widx = np.asarray(columns["waferIndex"], dtype=np.float64)

np.savez(os.path.join(OUT, "index.npz"), offset=offset, height=height, width=width, die_size=die, wafer_index=widx)
np.savez(os.path.join(OUT, "meta.npz"), lot=lot, label=failure, split_tag=split_tag)
u, c = np.unique(failure, return_counts=True)
print(json.dumps({"rows": int(n), "maps": int((ref>=0).sum()), "labels": dict(zip(u.tolist(), c.tolist()))}))
print("done in %.0fs" % (time.time()-t))
