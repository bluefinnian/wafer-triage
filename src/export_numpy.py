"""Export the deployed CNN to plain NumPy arrays (batch norm folded into the convolutions) so the triage
app can run without PyTorch, e.g. in the browser.
Usage: python export_numpy.py ../models/final            (every member and the multi-label model in calibration.json -> <name>_np.npz)
       python export_numpy.py model.pt model_np.npz      (one file)"""
import json, os
import sys
import numpy as np
import torch


def main(src, dst):
    sd = torch.load(src, weights_only=True)
    out = {}
    for b in (1, 2, 3):
        for j, (ci, bi) in enumerate([(0, 1), (3, 4)]):
            w = sd[f"trunk.b{b}.{ci}.weight"].double()
            g, beta = sd[f"trunk.b{b}.{bi}.weight"].double(), sd[f"trunk.b{b}.{bi}.bias"].double()
            mu, var = sd[f"trunk.b{b}.{bi}.running_mean"].double(), sd[f"trunk.b{b}.{bi}.running_var"].double()
            s = g / torch.sqrt(var + 1e-5)
            out[f"b{b}c{j}_w"] = (w * s[:, None, None, None]).float().numpy()
            out[f"b{b}c{j}_b"] = (beta - mu * s).float().numpy()
    out["head_w"], out["head_b"] = sd["head.1.weight"].numpy(), sd["head.1.bias"].numpy()
    np.savez(dst, **out)


def main_dir(d):
    c = json.load(open(os.path.join(d, "calibration.json"))); ml = c.get("multilabel", {})
    files = c.get("members", ["model.pt"]) + ([ml["file"]] if ml else []) + ([ml["ensemble"]["file"]] if "ensemble" in ml else []) + \
        c.get("no_review", {}).get("second_check", {}).get("detectors", [])
    for f in files: main(os.path.join(d, f), os.path.join(d, f[:-3] + "_np.npz")); print("wrote", f[:-3] + "_np.npz")


if __name__ == "__main__":
    if len(sys.argv) == 2: main_dir(sys.argv[1])
    else: main(*sys.argv[1:3])
