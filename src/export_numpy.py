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


if __name__ == "__main__":
    if len(sys.argv) == 2:
        d = sys.argv[1]
        c = json.load(open(os.path.join(d, "calibration.json")))
        for f in c.get("members", ["model.pt"]) + ([c["multilabel"]["file"]] if "multilabel" in c else []) + \
                ([c["multilabel"]["ensemble"]["file"]] if "ensemble" in c.get("multilabel", {}) else []):
            main(os.path.join(d, f), os.path.join(d, f[:-3] + "_np.npz")); print("wrote", f[:-3] + "_np.npz")
    else:
        main(*sys.argv[1:3])
