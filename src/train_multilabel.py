"""Multi-label CNN (8 sigmoid outputs, one per defect type; no output above threshold = no defect) on the common
52x52 grid. --data mwm: MixedWM38 only. --data joint: WM-811K + MixedWM38 together.
Loss: binary cross-entropy per label with pos_weight = sqrt(negatives/positives) on the training set.
Model selection: best mean per-label F1 (threshold 0.5) on the validation maps of the datasets trained on."""
import argparse, json, os, time
import numpy as np, torch, torch.nn.functional as F
from wt_data import to_tensor, augment
from wt_model import Classifier
from ml_data import build, LABELS
p = argparse.ArgumentParser(); p.add_argument("--data", choices=["mwm", "joint"], required=True); p.add_argument("--out", required=True)
p.add_argument("--epochs", type=int, default=12); p.add_argument("--seed", type=int, default=0); p.add_argument("--bs", type=int, default=256)
a = p.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(int(os.environ.get("NTHREADS", 4)))
R = build(); srcs = ["mwm"] if a.data == "mwm" else ["wm", "mwm"]
Xtr = np.concatenate([R[f"{s}_train_X"] for s in srcs]); Ytr = np.concatenate([R[f"{s}_train_Y"] for s in srcs]).astype(np.float32)
pw = torch.tensor(np.sqrt((len(Ytr) - Ytr.sum(0)) / np.maximum(Ytr.sum(0), 1)), dtype=torch.float32)
model = Classifier(n_classes=8); opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
steps = a.epochs * int(np.ceil(len(Xtr) / a.bs)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
def logits(X, bs=2048):
    model.eval()
    with torch.no_grad(): return torch.cat([model(to_tensor(X[i:i + bs])) for i in range(0, len(X), bs)]).numpy()
def f1s(Y, P):
    tp = (Y & P).sum(0); return 2 * tp / np.maximum(Y.sum(0) + P.sum(0), 1)
os.makedirs(a.out, exist_ok=True); best, log = -1, []
for ep in range(a.epochs):
    model.train(); t = time.time(); perm = np.random.permutation(len(Xtr)); tot = 0
    for i in range(0, len(perm), a.bs):
        b = np.sort(perm[i:i + a.bs]); x = augment(to_tensor(Xtr[b])); y = torch.from_numpy(Ytr[b])
        loss = F.binary_cross_entropy_with_logits(model(x), y, pos_weight=pw)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(b)
    sc = {}
    for s in srcs:
        Yv = R[f"{s}_validation_Y"].astype(bool); Pv = logits(R[f"{s}_validation_X"]) > 0
        f = f1s(Yv, Pv); sc[s] = float(f[Yv.sum(0) > 0].mean())
    score = float(np.mean(list(sc.values()))); log.append({"epoch": ep, "loss": tot / len(perm), "val_mean_label_f1": sc, "sec": time.time() - t}); print(log[-1], flush=True)
    if score > best: best = score; torch.save(model.state_dict(), f"{a.out}/model.pt")
model.load_state_dict(torch.load(f"{a.out}/model.pt", weights_only=True))
np.savez(f"{a.out}/logits.npz", **{f"{s}_{part}": logits(R[f"{s}_{part}_X"]) for s in ["wm", "mwm"] for part in ["validation", "test"]})
json.dump({"args": vars(a), "pos_weight": dict(zip(LABELS, pw.numpy().round(2).tolist())), "log": log, "best": best}, open(f"{a.out}/train_log.json", "w"), indent=1)
