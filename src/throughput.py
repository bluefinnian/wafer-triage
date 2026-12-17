"""Maps per second on ONE CPU thread, end to end (resize raw map -> tensor -> CNN -> calibrated softmax).
Uses 5,000 raw test-lot maps of their original sizes, all routing rules included (novelty gate too).
Reports batch sizes 1 and 256. Usage: throughput.py MAPS_NPZ MODEL_DIR OUT_JSON"""
import sys, time, json, os
import numpy as np
import torch
torch.set_num_threads(1); torch.set_num_interop_threads(1)
from wt_infer import Triage
raw = np.load(sys.argv[1], allow_pickle=False); maps = [raw[k] for k in raw.files]
tri = Triage(sys.argv[2]); res = {"cpu": os.popen("lscpu | grep 'Model name'").read().strip(), "n_maps": len(maps)}
tri.triage(maps[:64])  # warm-up
for bs in [1, 256]:
    t = time.perf_counter()
    for i in range(0, len(maps), bs): tri.triage(maps[i:i + bs])
    dt = time.perf_counter() - t; res["batch_%d" % bs] = {"seconds": dt, "maps_per_second": len(maps) / dt}
print(json.dumps(res, indent=1)); json.dump(res, open(sys.argv[3], "w"), indent=1)
