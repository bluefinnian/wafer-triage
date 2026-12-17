"""Cache calibrated probabilities for all 811,457 maps (deployed single model, T from calibration.json)."""
import numpy as np, torch, json, os, time
from wt_data import WaferData, to_tensor
from wt_model import Classifier
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); torch.set_num_threads(4)
D = WaferData(); c = json.load(open(f"{ROOT}/models/final/calibration.json")); T = c["temperature"]
m = Classifier(); m.load_state_dict(torch.load(f"{ROOT}/models/final/model.pt", weights_only=True)); m.eval()
N = D.maps.shape[0]; P = np.zeros((N, 9), np.float32); t = time.time()
with torch.no_grad():
    for i in range(0, N, 8192):
        P[i:i + 8192] = torch.softmax(m(to_tensor(np.asarray(D.maps[i:i + 8192]))) / T, 1).numpy()
        if i % 81920 == 0: print(i, time.time() - t, flush=True)
np.save(f"{ROOT}/data/P_all.npy", P); print("done", time.time() - t)
