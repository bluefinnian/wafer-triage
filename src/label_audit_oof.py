"""Out-of-fold class probabilities for every labelled WM-811K map, for the label clean-up pass (label_audit.py).

All 172,950 labelled maps (train + validation + test lots together) are cut into 5 folds by lot
(StratifiedGroupKFold, seed 20261219), so no map is scored by a model that saw its lot. Each fold trains the shipped
recipe (train_classifier.py: 32x32 CNN, class weights 1/sqrt(n), AdamW + OneCycle lr 2e-3, batch 256, rotation/flip
augmentation) for --epochs epochs and scores its held-out fold with the last epoch (no early stopping, so nothing
from the held-out fold picks the model).

Input: data/wm/labelled32_maps.npy + labelled32_meta.npz (see /mnt/project-files/wm811k/staged/README.md).
Output: data/label_audit/oof_fold<k>.npz (positions, logits). Usage: python label_audit_oof.py --fold 0 [--seed 0]"""
import argparse, os, sys, time, json
import numpy as np, torch, torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wt_data import to_tensor, augment, ROOT
from wt_model import Classifier

p = argparse.ArgumentParser(); p.add_argument("--fold", type=int, required=True); p.add_argument("--seed", type=int, default=0)
p.add_argument("--epochs", type=int, default=10); p.add_argument("--bs", type=int, default=256); p.add_argument("--lr", type=float, default=2e-3)
a = p.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(int(os.environ.get("NTHREADS", 4)))

D = f"{ROOT}/data/wm"; M = np.load(f"{D}/labelled32_maps.npy", mmap_mode="r"); meta = np.load(f"{D}/labelled32_meta.npz")
y, lot = meta["label"], meta["lot"]
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=20261219).split(np.zeros(len(y)), y, lot))
tr, ho = folds[a.fold]
X = np.asarray(M[tr]); yt = y[tr]
c = np.bincount(yt, minlength=9); w = 1 / np.sqrt(c); W = torch.tensor(w / w.mean(), dtype=torch.float32)
model = Classifier(); opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * int(np.ceil(len(X) / a.bs)))
log = []
for ep in range(a.epochs):
    model.train(); t = time.time(); perm = np.random.permutation(len(X)); tot = 0
    for i in range(0, len(perm), a.bs):
        b = perm[i:i + a.bs]; loss = F.cross_entropy(model(augment(to_tensor(X[b]))), torch.from_numpy(yt[b]), weight=W)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(b)
    log.append({"epoch": ep, "train_loss": tot / len(perm), "sec": round(time.time() - t, 1)}); print(log[-1], flush=True)
model.eval(); Xh = np.asarray(M[ho]); out = []
with torch.no_grad():
    for k in range(4):   # average logits over the 4 rotations (labels are rotation invariant)
        out.append(torch.cat([model(torch.rot90(to_tensor(Xh[i:i + 2048]), k, dims=(2, 3))) for i in range(0, len(Xh), 2048)]).numpy())
os.makedirs(f"{ROOT}/data/label_audit", exist_ok=True)
np.savez(f"{ROOT}/data/label_audit/oof_fold{a.fold}_s{a.seed}.npz", pos=ho, logits=np.mean(out, 0), log=json.dumps(log))
