"""Train the supervised CNN on the lot-grouped split.

Imbalance handling: class-weighted cross-entropy, weight_c proportional to 1/sqrt(n_c) (inverse square-root
frequency, normalised to mean 1 over classes). Model selection: best validation macro-F1 over epochs.
Optional --init loads a self-supervised trunk (semi-supervised variant)."""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from wt_data import WaferData, to_tensor, augment, CLASSES, ROOT
from wt_model import Classifier

p = argparse.ArgumentParser()
p.add_argument("--out", required=True); p.add_argument("--epochs", type=int, default=12)
p.add_argument("--init", default=None); p.add_argument("--seed", type=int, default=0)
p.add_argument("--bs", type=int, default=256); p.add_argument("--lr", type=float, default=2e-3)
a = p.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(int(os.environ.get("NTHREADS", 4)))
D = WaferData(); S = D.split()
ytr = D.y_all[S["train"]]
cnt = np.bincount(ytr, minlength=9)
w = 1 / np.sqrt(cnt); w = w / w.mean()
W = torch.tensor(w, dtype=torch.float32)
model = Classifier()
if a.init:
    sd = torch.load(a.init, weights_only=True)
    model.trunk.load_state_dict({k[len("trunk."):]: v for k, v in sd.items() if k.startswith("trunk.")})
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
steps = a.epochs * int(np.ceil(len(S["train"]) / a.bs))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)

def predict(model, rows, bs=2048):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            out.append(model(to_tensor(D.maps[np.sort(rows[i:i + bs])] if False else D.maps[rows[i:i + bs]])))
    return torch.cat(out).numpy()

def macro_f1(y, p):
    C = np.bincount(y * 9 + p, minlength=81).reshape(9, 9); tp = np.diag(C).astype(float)
    r = tp / np.maximum(C.sum(1), 1); pr = tp / np.maximum(C.sum(0), 1)
    return float(np.mean(np.where(r + pr > 0, 2 * r * pr / np.maximum(r + pr, 1e-12), 0)))

os.makedirs(a.out, exist_ok=True)
best, log = -1, []
vrows = S["validation"]; yv = D.y_all[vrows]
for ep in range(a.epochs):
    model.train(); t = time.time()
    perm = np.random.permutation(S["train"]); tot = 0
    for i in range(0, len(perm), a.bs):
        rows = np.sort(perm[i:i + a.bs])
        x = augment(to_tensor(D.maps[rows])); y = torch.from_numpy(D.y_all[rows])
        loss = F.cross_entropy(model(x), y, weight=W)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(rows)
    lv = predict(model, vrows); f = macro_f1(yv, lv.argmax(1))
    log.append({"epoch": ep, "train_loss": tot / len(perm), "val_macro_f1": f, "sec": time.time() - t})
    print(log[-1], flush=True)
    if f > best:
        best = f; torch.save(model.state_dict(), os.path.join(a.out, "model.pt"))
json.dump({"args": vars(a), "class_weights": dict(zip(CLASSES, w.round(3).tolist())), "log": log, "best_val_macro_f1": best},
          open(os.path.join(a.out, "train_log.json"), "w"), indent=1)
