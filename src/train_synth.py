"""Does synthetic training data help? Trains the 9-class CNN with the exact train_classifier.py recipe (32x32, class
weights 1/sqrt(n), AdamW + OneCycle lr 2e-3, batch 256, 12 epochs, best epoch by WM-811K validation macro-F1) on

  --data real     WM-811K train lots only (the baseline, same as the shipped model)
  --data mixed    WM-811K train lots + synthetic train set (single-label maps; class weights from the combined counts)
  --data pretrain synthetic train set for --pre-epochs, then the real recipe on WM-811K (synthetic pre-training)

Model selection uses only WM-811K validation lots, so the synthetic held-out test and stress sets stay unseen.
Input: data/wm/labelled32_maps.npy + labelled32_meta.npz + grouped_by_lot/*.txt (positions in labelled order),
data/synth/train.npz. Writes <out>/model.pt, train_log.json and test logits on every evaluation set (eval_synth.py)."""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wt_data import to_tensor, augment, CLASSES, ROOT
from wt_model import Classifier

p = argparse.ArgumentParser(); p.add_argument("--data", choices=["real", "mixed", "pretrain"], required=True)
p.add_argument("--out", required=True); p.add_argument("--epochs", type=int, default=12); p.add_argument("--pre-epochs", type=int, default=4)
p.add_argument("--seed", type=int, default=0); p.add_argument("--bs", type=int, default=256); p.add_argument("--lr", type=float, default=2e-3)
a = p.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(int(os.environ.get("NTHREADS", 4)))

D = f"{ROOT}/data/wm"; M = np.load(f"{D}/labelled32_maps.npy", mmap_mode="r"); y_all = np.load(f"{D}/labelled32_meta.npz")["label"]
sp = {k: np.loadtxt(f"{D}/grouped_by_lot/{k}.txt", dtype=int) for k in ["train", "validation", "test"]}
Xr, yr = np.asarray(M[sp["train"]]), y_all[sp["train"]]
S = np.load(f"{ROOT}/data/synth/train.npz"); single = S["y9"] >= 0; Xs, ys = S["X32"][single], S["y9"][single].astype(np.int64)


def weights(y):
    c = np.bincount(y, minlength=9); w = 1 / np.sqrt(c); return torch.tensor(w / w.mean(), dtype=torch.float32)


def predict(model, X, bs=2048):
    model.eval()
    with torch.no_grad(): return torch.cat([model(to_tensor(X[i:i + bs])) for i in range(0, len(X), bs)]).numpy()


def macro_f1(y, p):
    C = np.bincount(y * 9 + p, minlength=81).reshape(9, 9); tp = np.diag(C).astype(float)
    r = tp / np.maximum(C.sum(1), 1); pr = tp / np.maximum(C.sum(0), 1)
    return float(np.mean(np.where(r + pr > 0, 2 * r * pr / np.maximum(r + pr, 1e-12), 0)))


def run(model, X, y, epochs, select):
    W = weights(y); opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=epochs * int(np.ceil(len(X) / a.bs)))
    best, log, state = -1, [], None
    Xv, yv = np.asarray(M[sp["validation"]]), y_all[sp["validation"]]
    for ep in range(epochs):
        model.train(); t = time.time(); perm = np.random.permutation(len(X)); tot = 0
        for i in range(0, len(perm), a.bs):
            b = perm[i:i + a.bs]; x = augment(to_tensor(X[b])); yy = torch.from_numpy(y[b])
            loss = F.cross_entropy(model(x), yy, weight=W); opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(b)
        f = macro_f1(yv, predict(model, Xv).argmax(1))
        log.append({"epoch": ep, "train_loss": tot / len(perm), "val_macro_f1_wm": f, "sec": round(time.time() - t, 1)}); print(log[-1], flush=True)
        if not select or f > best: best = f; state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state); return best, log


os.makedirs(a.out, exist_ok=True); model = Classifier(); logs = {}
if a.data == "real":
    best, logs["main"] = run(model, Xr, yr, a.epochs, True)
elif a.data == "mixed":
    best, logs["main"] = run(model, np.concatenate([Xr, Xs]), np.concatenate([yr, ys]), a.epochs, True)
else:
    _, logs["synthetic_pretrain"] = run(model, Xs, ys, a.pre_epochs, False)
    best, logs["main"] = run(model, Xr, yr, a.epochs, True)
torch.save(model.state_dict(), f"{a.out}/model.pt")
json.dump({"args": vars(a), "best_val_macro_f1_wm": best, "n_train_real": int(len(Xr)), "n_train_synth": int(len(Xs)) if a.data != "real" else 0,
           "log": logs}, open(f"{a.out}/train_log.json", "w"), indent=1)
