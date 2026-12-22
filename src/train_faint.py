"""Retraining aimed at faint defects (patterns where only part of the dies in the pattern fail). Same recipe as the
shipped 9-class CNN (train_classifier.py / train_synth.py: 32x32, class weights 1/sqrt(n), AdamW + OneCycle lr 2e-3,
batch 256, 12 epochs, rotation/flip, best epoch by WM-811K validation macro-F1), with three switches:

  --labels orig|clean   WM-811K training labels: the original ones, or labels/wm811k_labels_clean_v1.csv (maps marked
                        "exclude" are dropped, "relabel" maps take the reviewed label; validation keeps its original
                        labels for model selection so the comparison between arms is fair)
  --thin P              with probability P a training map is made fainter: each failing die is kept with probability
                        u ~ U(0.35, 1) and passing dies turn failing with probability v ~ U(0, 0.04) (background
                        noise). Real maps only; the label is kept.
  --synth none|faint    add data/synth/faint.npz: synthetic single-type maps with pattern fill 15-50% (+ good wafers),
                        built by build_faint_synth.py from its own seed (303), never from the held-out seeds.

Writes <out>/model.pt and train_log.json. Usage: python train_faint.py --labels clean --thin 0.5 --out ../models/faint/x"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wt_data import to_tensor, augment, ROOT
from wt_model import Classifier
from clean_labels import load_clean_wm

p = argparse.ArgumentParser(); p.add_argument("--labels", choices=["orig", "clean"], required=True)
p.add_argument("--thin", type=float, default=0.0); p.add_argument("--synth", choices=["none", "faint"], default="none")
p.add_argument("--out", required=True); p.add_argument("--epochs", type=int, default=12); p.add_argument("--seed", type=int, default=0)
p.add_argument("--bs", type=int, default=256); p.add_argument("--lr", type=float, default=2e-3)
a = p.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(int(os.environ.get("NTHREADS", 4)))
rng = np.random.default_rng(a.seed + 1000)

D = f"{ROOT}/data/wm"; M = np.load(f"{D}/labelled32_maps.npy", mmap_mode="r"); y_orig = np.load(f"{D}/labelled32_meta.npz")["label"]
sp = {k: np.loadtxt(f"{D}/grouped_by_lot/{k}.txt", dtype=int) for k in ["train", "validation"]}
tr = sp["train"]; ytr = y_orig[tr]
if a.labels == "clean":
    yc, keep = load_clean_wm(); tr = tr[keep[tr]]; ytr = yc[tr]
X, y = np.asarray(M[tr]), ytr.astype(np.int64); real = np.ones(len(X), bool)
if a.synth == "faint":
    S = np.load(f"{ROOT}/data/synth/faint.npz"); X = np.concatenate([X, S["X32"]]); y = np.concatenate([y, S["y9"].astype(np.int64)])
    real = np.concatenate([real, np.zeros(len(S["y9"]), bool)])
Xv, yv = np.asarray(M[sp["validation"]]), y_orig[sp["validation"]]


def thin(xb, isreal):
    """Make a share of the real maps fainter (see module doc). xb: uint8 (B,32,32) codes 0/1/2."""
    xb = xb.copy(); B = len(xb)
    pick = isreal & (rng.random(B) < a.thin)
    for i in np.flatnonzero(pick):
        m = xb[i]; f = m == 2; ok = m == 1
        m[f & (rng.random(m.shape) > rng.uniform(0.35, 1.0))] = 1
        m[ok & (rng.random(m.shape) < rng.uniform(0.0, 0.04))] = 2
    return xb


def macro_f1(y, p):
    C = np.bincount(y * 9 + p, minlength=81).reshape(9, 9); tp = np.diag(C).astype(float)
    r = tp / np.maximum(C.sum(1), 1); pr = tp / np.maximum(C.sum(0), 1)
    return float(np.mean(np.where(r + pr > 0, 2 * r * pr / np.maximum(r + pr, 1e-12), 0)))


def predict(model, X, bs=2048):
    model.eval()
    with torch.no_grad(): return torch.cat([model(to_tensor(X[i:i + bs])) for i in range(0, len(X), bs)]).numpy()


c = np.bincount(y, minlength=9); w = 1 / np.sqrt(c); W = torch.tensor(w / w.mean(), dtype=torch.float32)
model = Classifier(); opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * int(np.ceil(len(X) / a.bs)))
best, log, state = -1, [], None
for ep in range(a.epochs):
    model.train(); t = time.time(); perm = np.random.permutation(len(X)); tot = 0
    for i in range(0, len(perm), a.bs):
        b = np.sort(perm[i:i + a.bs]); xb = thin(X[b], real[b]) if a.thin > 0 else X[b]
        loss = F.cross_entropy(model(augment(to_tensor(xb))), torch.from_numpy(y[b]), weight=W)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(b)
    f = macro_f1(yv, predict(model, Xv).argmax(1))
    log.append({"epoch": ep, "train_loss": tot / len(perm), "val_macro_f1": f, "sec": round(time.time() - t, 1)}); print(log[-1], flush=True)
    if f > best:
        best = f; state = {k: v.clone() for k, v in model.state_dict().items()}
        os.makedirs(a.out, exist_ok=True); torch.save(state, f"{a.out}/model.pt")   # saved as it goes, so a stopped run keeps its best epoch
json.dump({"args": vars(a), "best_val_macro_f1": best, "n_train_real": int(real.sum()), "n_train_synth": int((~real).sum()), "log": log},
          open(f"{a.out}/train_log.json", "w"), indent=1)
