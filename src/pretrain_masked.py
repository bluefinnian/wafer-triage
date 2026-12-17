"""Self-supervised pretext on unlabelled maps: masked failing-die reconstruction.

Each 32x32 map is cut into sixteen 8x8 patches; 6 random patches have their failing-die channel zeroed
(the on-wafer channel stays visible). The network reconstructs the failing-die channel, and the loss
(binary cross-entropy) counts on-wafer cells inside the hidden patches only.

Only unlabelled maps whose lot is NOT in the validation or test split are used, so no test-lot
information reaches the encoder."""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from wt_data import WaferData, to_tensor, augment
from wt_model import MaskedReconstructor

p = argparse.ArgumentParser()
p.add_argument("--out", required=True); p.add_argument("--steps", type=int, default=2400)
p.add_argument("--bs", type=int, default=256); p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(4)
D = WaferData(); S = D.split()
pool = D.unlabeled_rows_outside(np.concatenate([S["validation"], S["test"]]))
print("pretext pool", len(pool), flush=True)
m = MaskedReconstructor()
opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=a.steps)
log = []; t = time.time(); run = 0
for step in range(a.steps):
    rows = np.sort(np.random.choice(pool, a.bs, replace=False))
    x = augment(to_tensor(D.maps[rows]))
    target = x[:, 1:2].clone()
    hide = torch.zeros(a.bs, 16)
    for b in range(a.bs): hide[b, torch.randperm(16)[:6]] = 1
    hide = hide.view(a.bs, 1, 4, 4).repeat_interleave(8, 2).repeat_interleave(8, 3)
    xin = x.clone(); xin[:, 1:2] *= (1 - hide)
    logits = m(xin)
    wmask = hide * x[:, 0:1]
    loss = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * wmask).sum() / wmask.sum().clamp(min=1)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step(); run = 0.98 * run + 0.02 * loss.item() if step else loss.item()
    if step % 200 == 0 or step == a.steps - 1:
        log.append({"step": step, "loss_ema": run, "sec": time.time() - t}); print(log[-1], flush=True)
os.makedirs(a.out, exist_ok=True)
torch.save(m.state_dict(), os.path.join(a.out, "pretext.pt"))
json.dump({"args": vars(a), "pool_size": int(len(pool)), "log": log}, open(os.path.join(a.out, "pretext_log.json"), "w"), indent=1)
