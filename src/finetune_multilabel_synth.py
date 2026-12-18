"""Teach the shipped multi-label type model to name mixed defects drawn in a new style, without losing what it
does on real wafers.

Starts from models/final/multilabel.pt and fine-tunes for a few epochs at a low learning rate on
  real maps (WM-811K + MixedWM38 train)  : BCE on the true labels  +  a "stay close" term (BCE towards the shipped
                                           model's own probabilities, weight --distill), so real-data behaviour
                                           only moves where the labels say it should;
  synthetic maps (data/synth/train.npz)  : BCE on the true labels, a fraction --synth-frac of each batch.
Model selection: mean per-label F1 on the WM-811K + MixedWM38 validation splits plus exact-set on the synthetic
validation set (seed 202, its own maps); the synthetic TEST set (seed 9001) is never seen. Score with
eval_multilabel_synth.py.

    python src/finetune_multilabel_synth.py --out models/synth_exp/ml_ft_s0 --seed 0"""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wt_data import to_tensor, augment, ROOT
from wt_model import Classifier
from synth_wafer import DEFECTS
from eval_multilabel_lib import best_thr

p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--epochs", type=int, default=3)
p.add_argument("--seed", type=int, default=0); p.add_argument("--bs", type=int, default=256)
p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--distill", type=float, default=1.0)
p.add_argument("--synth-frac", type=float, default=0.25)
p.add_argument("--init", default=os.path.join(ROOT, "models", "final", "multilabel.pt"))
a = p.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(int(os.environ.get("NTHREADS", 4)))

R = {**np.load(f"{ROOT}/data/wm/multilabel52_train.npz"), **np.load(f"{ROOT}/data/wm/multilabel52_validation.npz")}
S = np.load(f"{ROOT}/data/synth/train.npz"); SV = np.load(f"{ROOT}/data/synth/validation.npz")
Xr = np.concatenate([R["wm_train_X"], R["mwm_train_X"]]); Yr = np.concatenate([R["wm_train_Y"], R["mwm_train_Y"]]).astype(np.float32)
Xs, Ys = S["X52"], S["Y"].astype(np.float32)
Yall = np.concatenate([Yr, Ys])
pw = torch.tensor(np.sqrt((len(Yall) - Yall.sum(0)) / np.maximum(Yall.sum(0), 1)), dtype=torch.float32)

teacher = Classifier(n_classes=8); teacher.load_state_dict(torch.load(a.init, weights_only=True)); teacher.eval()
model = Classifier(n_classes=8); model.load_state_dict(torch.load(a.init, weights_only=True))
n_s = int(round(a.bs * a.synth_frac)); n_r = a.bs - n_s
steps = a.epochs * int(np.ceil(len(Xr) / n_r))
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)


def logits(m, X, bs=2048):
    m.eval()
    with torch.no_grad(): return torch.cat([m(to_tensor(X[i:i + bs])) for i in range(0, len(X), bs)]).numpy()


def f1s(Y, P):
    tp = (Y & P).sum(0); return 2 * tp / np.maximum(Y.sum(0) + P.sum(0), 1)


def val_score():
    sc = {}
    for s in ["wm", "mwm"]:
        Yv = R[f"{s}_validation_Y"].astype(bool); Pv = logits(model, R[f"{s}_validation_X"]) > 0
        f = f1s(Yv, Pv); sc[s] = float(f[Yv.sum(0) > 0].mean())
    Ysv = SV["Y"].astype(bool); Psv = 1 / (1 + np.exp(-logits(model, SV["X52"])))
    mixed = Ysv.sum(1) > 1
    sc["synth_val_mixed_exact_at_0.5"] = float(((Psv >= 0.5) == Ysv).all(1)[mixed].mean())
    return sc


os.makedirs(a.out, exist_ok=True); best, log = -1, []
sc0 = val_score(); log.append({"epoch": -1, "val": sc0}); print(log[-1], flush=True)
for ep in range(a.epochs):
    model.train(); t = time.time(); perm = np.random.permutation(len(Xr)); tot = 0; nb = 0
    for i in range(0, len(perm), n_r):
        br = perm[i:i + n_r]; bs_ = np.random.randint(0, len(Xs), n_s)
        x = augment(to_tensor(np.concatenate([Xr[br], Xs[bs_]])))
        y = torch.from_numpy(np.concatenate([Yr[br], Ys[bs_]]))
        with torch.no_grad(): soft = torch.sigmoid(teacher(x[:len(br)]))
        model.train(); out = model(x)
        loss = F.binary_cross_entropy_with_logits(out, y, pos_weight=pw)
        if a.distill > 0:
            loss = loss + a.distill * F.binary_cross_entropy_with_logits(out[:len(br)], soft)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item(); nb += 1
    sc = val_score()
    score = float(np.mean([sc["wm"], sc["mwm"]]))
    log.append({"epoch": ep, "loss": tot / nb, "val": sc, "sec": round(time.time() - t, 1)}); print(log[-1], flush=True)
    torch.save(model.state_dict(), f"{a.out}/model_ep{ep}.pt")
# Selection rule (fixed before looking at any test set): the last epoch whose real-data validation F1 is within
# 0.002 of the shipped model's; among those, the best synthetic-validation mixed exact.
ok = [l for l in log[1:] if np.mean([l["val"]["wm"], l["val"]["mwm"]]) >= np.mean([sc0["wm"], sc0["mwm"]]) - 0.002]
pick = max(ok, key=lambda l: l["val"]["synth_val_mixed_exact_at_0.5"]) if ok else None
if pick is not None:
    os.replace(f"{a.out}/model_ep{pick['epoch']}.pt", f"{a.out}/model.pt")
json.dump({"args": vars(a), "labels": DEFECTS, "n_train": {"real": int(len(Xr)), "synthetic": int(len(Xs))},
           "pos_weight": pw.numpy().round(2).tolist(), "log": log,
           "picked_epoch": None if pick is None else pick["epoch"],
           "pick_rule": "real-data val F1 within 0.002 of shipped; then best synthetic-val mixed exact"},
          open(f"{a.out}/train_log.json", "w"), indent=1)
print("picked", None if pick is None else pick["epoch"])
