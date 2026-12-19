"""Out-of-fold label probabilities for every MixedWM38 map, for the label clean-up pass (label_audit.py).

All 38,015 maps are cut into 5 folds (StratifiedGroupKFold by label combination, grouped by the near-duplicate groups
of mwm38_split.py, seed 20261219), so a map and its near-copies are never on both sides. Each fold trains the small
CNN of wt_model.py with 8 sigmoid outputs at native 52x52 (BCE, AdamW + OneCycle lr 2e-3, batch 256, rotation/flip
augmentation) for --epochs epochs and scores its held-out fold with the last epoch, averaged over the 4 rotations.
Maps holding the undocumented value 3 are scored but not trained on.

Input: data/mixedwm38/mwm38.npz, data/mixedwm38/split.npz. Output: data/label_audit/mwm_oof_fold<k>.npz.
Label order: MixedWM38's own (ml_data.MWM_ORDER). Usage: python label_audit_oof_mwm.py --fold 0"""
import argparse, os, sys, time, json
import numpy as np, torch, torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wt_data import to_tensor, augment, ROOT
from wt_model import Classifier

p = argparse.ArgumentParser(); p.add_argument("--fold", type=int, required=True); p.add_argument("--seed", type=int, default=0)
p.add_argument("--epochs", type=int, default=10); p.add_argument("--bs", type=int, default=256); p.add_argument("--lr", type=float, default=2e-3)
a = p.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(int(os.environ.get("NTHREADS", 4)))

z = np.load(f"{ROOT}/data/mixedwm38/mwm38.npz"); X, Y = z["X"], z["Y"].astype(np.float32); g = np.load(f"{ROOT}/data/mixedwm38/split.npz")["group"]
combo = (z["Y"] * (2 ** np.arange(8))).sum(1)
tr, ho = list(StratifiedGroupKFold(5, shuffle=True, random_state=20261219).split(X, combo, g))[a.fold]
tr = tr[~(X[tr] == 3).any((1, 2))]
Xt = np.minimum(X[tr], 2); Yt = Y[tr]
model = Classifier(n_classes=8); opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * int(np.ceil(len(Xt) / a.bs)))
log = []
for ep in range(a.epochs):
    model.train(); t = time.time(); perm = np.random.permutation(len(Xt)); tot = 0
    for i in range(0, len(perm), a.bs):
        b = perm[i:i + a.bs]; loss = F.binary_cross_entropy_with_logits(model(augment(to_tensor(Xt[b]))), torch.from_numpy(Yt[b]))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(b)
    log.append({"epoch": ep, "train_loss": tot / len(perm), "sec": round(time.time() - t, 1)}); print(log[-1], flush=True)
model.eval(); Xh = np.minimum(X[ho], 2); out = []
with torch.no_grad():
    for k in range(4):
        out.append(torch.cat([model(torch.rot90(to_tensor(Xh[i:i + 1024]), k, dims=(2, 3))) for i in range(0, len(Xh), 1024)]).numpy())
os.makedirs(f"{ROOT}/data/label_audit", exist_ok=True)
np.savez(f"{ROOT}/data/label_audit/mwm_oof_fold{a.fold}_s{a.seed}.npz", pos=ho, logits=np.mean(out, 0), log=json.dumps(log))
