"""Multi-label type model (8 sigmoids, 52x52) trained like train_multilabel.py --data joint, plus the synthetic
training set (single-type, none and 2-4 type mixtures). Same loss (BCE with pos_weight sqrt(neg/pos) from the
combined training set), optimiser, schedule and epochs. Model selection: mean per-label F1 on the WM-811K and
MixedWM38 validation splits only, so the synthetic held-out sets stay unseen. Compare with the shipped
models/final/multilabel.pt (the same recipe without synthetic maps) using eval_multilabel_synth.py.
Input: data/wm/multilabel52_{train,validation}.npz (ml_data.build() cache), data/synth/train.npz."""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wt_data import to_tensor, augment, ROOT
from wt_model import Classifier
from synth_wafer import DEFECTS

p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--epochs", type=int, default=12)
p.add_argument("--seed", type=int, default=0); p.add_argument("--bs", type=int, default=256)
a = p.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(int(os.environ.get("NTHREADS", 4)))
R = {**np.load(f"{ROOT}/data/wm/multilabel52_train.npz"), **np.load(f"{ROOT}/data/wm/multilabel52_validation.npz")}
S = np.load(f"{ROOT}/data/synth/train.npz")
Xtr = np.concatenate([R["wm_train_X"], R["mwm_train_X"], S["X52"]])
Ytr = np.concatenate([R["wm_train_Y"], R["mwm_train_Y"], S["Y"]]).astype(np.float32)
pw = torch.tensor(np.sqrt((len(Ytr) - Ytr.sum(0)) / np.maximum(Ytr.sum(0), 1)), dtype=torch.float32)
model = Classifier(n_classes=8); opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=a.epochs * int(np.ceil(len(Xtr) / a.bs)))


def logits(X, bs=2048):
    model.eval()
    with torch.no_grad(): return torch.cat([model(to_tensor(X[i:i + bs])) for i in range(0, len(X), bs)]).numpy()


def f1s(Y, P):
    tp = (Y & P).sum(0); return 2 * tp / np.maximum(Y.sum(0) + P.sum(0), 1)


os.makedirs(a.out, exist_ok=True); best, log = -1, []
for ep in range(a.epochs):
    model.train(); t = time.time(); perm = np.random.permutation(len(Xtr)); tot = 0
    for i in range(0, len(perm), a.bs):
        b = perm[i:i + a.bs]; x = augment(to_tensor(Xtr[b])); y = torch.from_numpy(Ytr[b])
        loss = F.binary_cross_entropy_with_logits(model(x), y, pos_weight=pw)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(b)
    sc = {}
    for s in ["wm", "mwm"]:
        Yv = R[f"{s}_validation_Y"].astype(bool); Pv = logits(R[f"{s}_validation_X"]) > 0
        f = f1s(Yv, Pv); sc[s] = float(f[Yv.sum(0) > 0].mean())
    score = float(np.mean(list(sc.values()))); log.append({"epoch": ep, "loss": tot / len(perm), "val_mean_label_f1": sc, "sec": round(time.time() - t, 1)}); print(log[-1], flush=True)
    if score > best: best = score; torch.save(model.state_dict(), f"{a.out}/model.pt")
json.dump({"args": vars(a), "labels": DEFECTS, "n_train": {"wm": int(len(R["wm_train_X"])), "mwm": int(len(R["mwm_train_X"])), "synthetic": int(len(S["X52"]))},
           "pos_weight": pw.numpy().round(2).tolist(), "log": log, "best": best}, open(f"{a.out}/train_log.json", "w"), indent=1)
