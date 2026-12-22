"""Leave-combination-out check for the type models: how well is a MixedWM38 combination of defect types named when
no real map of that combination was seen in training?

Seven multi-type combinations (3 of 2 types, 3 of 3 types, 1 of 4 types, drawn with a fixed seed) are removed from
the MixedWM38 training and validation splits. Every single type in them still occurs in training, alone and in other
combinations. Then the type model is retrained with the shipped recipe (train_multilabel_synth.py: same CNN, loss,
optimiser, schedule, 12 epochs, model selection on WM-811K + MixedWM38 validation label-F1), either
  --recipe real   WM-811K + MixedWM38 (like models/final/multilabel.pt), or
  --recipe synth  the same plus the 66,000 synthetic training maps (like multilabel_synth.pt). Synthetic mixtures are
                  drawn at random, so they include the held-out combinations, but only in the generator's style.
Cleaned labels (labels/wm811k_labels_clean_v1.csv via clean_labels.load_clean_wm, and the MixedWM38 clean-up file when
given with --mwm-clean) are used for training and validation; excluded maps are left out.

    python src/train_multilabel_lco.py --recipe real  --out models/lco/real_s0
    python src/train_multilabel_lco.py --recipe synth --out models/lco/synth_s0
Scored by eval_multilabel_lco.py."""
import argparse, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wt_data import to_tensor, augment, ROOT, CLASSES
from wt_model import Classifier
from synth_wafer import DEFECTS

LCO_SEED = 20261219


def combo_key(Y): return np.array([int("".join(map(str, y)), 2) for y in Y.astype(int)])


def held_out_combos(Y_mwm_train):
    """The seven held-out combinations as 8-bit keys (same order as DEFECTS), drawn from those present in training."""
    keys = np.unique(combo_key(Y_mwm_train)); n = np.array([bin(k).count("1") for k in keys]); rng = np.random.default_rng(LCO_SEED)
    pick = [rng.choice(keys[n == m], c, replace=False) for m, c in [(2, 3), (3, 3), (4, 1)]]
    return sorted(int(k) for k in np.concatenate(pick))


def combo_name(k): return " + ".join(d for j, d in enumerate(DEFECTS) if (k >> (7 - j)) & 1) or "none"


def clean_wm(R, split):
    """Cleaned WM-811K multi-hot labels and keep mask for one split of the multilabel52 cache (rows -> labelled positions)."""
    from clean_labels import load_clean_wm
    y, keep = load_clean_wm(); meta_rows = np.load(f"{ROOT}/data/wm/labelled32_meta.npz")["row"]
    pos = {int(r): i for i, r in enumerate(meta_rows)}; p = np.array([pos[int(r)] for r in R[f"wm_{split}_rows"]])
    Y = np.zeros((len(p), 8), np.uint8); lab = y[p]; Y[lab > 0, lab[lab > 0] - 1] = 1
    return Y, keep[p]


def clean_mwm(R, split, path):
    """Cleaned MixedWM38 labels (npz with rows, Y, keep, keyed by MixedWM38 row index) for one split; identity if no file."""
    Y, rows = R[f"mwm_{split}_Y"].copy(), R[f"mwm_{split}_rows"]
    if not path: return Y, np.ones(len(Y), bool)
    z = np.load(path); idx = {int(r): i for i, r in enumerate(z["rows"])}; keep = np.ones(len(Y), bool)
    for i, r in enumerate(rows):
        j = idx.get(int(r))
        if j is not None: Y[i] = z["Y"][j]; keep[i] = bool(z["keep"][j])
    return Y, keep


def load_split(R, split, mwm_clean, held):
    Yw, kw = clean_wm(R, split); Ym, km = clean_mwm(R, split, mwm_clean)
    km &= ~np.isin(combo_key(Ym), held)
    return R[f"wm_{split}_X"][kw], Yw[kw], R[f"mwm_{split}_X"][km], Ym[km]


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--out", required=True); p.add_argument("--recipe", choices=["real", "synth"], required=True)
    p.add_argument("--mwm-clean", default=""); p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--bs", type=int, default=256)
    a = p.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(int(os.environ.get("NTHREADS", 4)))
    R = {**np.load(f"{ROOT}/data/wm/multilabel52_train.npz"), **np.load(f"{ROOT}/data/wm/multilabel52_validation.npz")}
    held = held_out_combos(R["mwm_train_Y"])
    Xw, Yw, Xm, Ym = load_split(R, "train", a.mwm_clean, held)
    V = dict(zip(["wm_X", "wm_Y", "mwm_X", "mwm_Y"], load_split(R, "validation", a.mwm_clean, held)))
    parts_X, parts_Y = [Xw, Xm], [Yw, Ym]; n_syn = 0
    if a.recipe == "synth":
        S = np.load(f"{ROOT}/data/synth/train.npz"); parts_X.append(S["X52"]); parts_Y.append(S["Y"]); n_syn = len(S["X52"])
    Xtr = np.concatenate(parts_X); Ytr = np.concatenate(parts_Y).astype(np.float32)
    pw = torch.tensor(np.sqrt((len(Ytr) - Ytr.sum(0)) / np.maximum(Ytr.sum(0), 1)), dtype=torch.float32)
    model = Classifier(n_classes=8); opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=a.epochs * int(np.ceil(len(Xtr) / a.bs)))

    def logits(X, bs=2048):
        model.eval()
        with torch.no_grad(): return torch.cat([model(to_tensor(X[i:i + bs])) for i in range(0, len(X), bs)]).numpy()

    def f1s(Y, P): tp = (Y & P).sum(0); return 2 * tp / np.maximum(Y.sum(0) + P.sum(0), 1)

    os.makedirs(a.out, exist_ok=True); best, log, start = -1, [], 0
    ck = f"{a.out}/resume.pt"   # per-epoch state, so a stopped run carries on where it left off
    if os.path.exists(ck):
        st = torch.load(ck, weights_only=False); model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        best, log, start = st["best"], st["log"], st["epoch"] + 1; np.random.set_state(st["np_rng"]); torch.set_rng_state(st["torch_rng"])
    print("held out:", [combo_name(k) for k in held], "| train wm %d mwm %d synthetic %d" % (len(Xw), len(Xm), n_syn), flush=True)
    for ep in range(start, a.epochs):
        model.train(); t = time.time(); perm = np.random.permutation(len(Xtr)); tot = 0
        for i in range(0, len(perm), a.bs):
            b = perm[i:i + a.bs]; x = augment(to_tensor(Xtr[b])); y = torch.from_numpy(Ytr[b])
            loss = F.binary_cross_entropy_with_logits(model(x), y, pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(b)
        sc = {}
        for s in ["wm", "mwm"]:
            Yv = V[f"{s}_Y"].astype(bool); f = f1s(Yv, logits(V[f"{s}_X"]) > 0); sc[s] = float(f[Yv.sum(0) > 0].mean())
        score = float(np.mean(list(sc.values()))); log.append({"epoch": ep, "loss": tot / len(perm), "val_mean_label_f1": sc, "sec": round(time.time() - t, 1)}); print(log[-1], flush=True)
        if score > best: best = score; torch.save(model.state_dict(), f"{a.out}/model.pt")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), best=best, log=log, epoch=ep,
                        np_rng=np.random.get_state(), torch_rng=torch.get_rng_state()), ck)
    os.remove(ck)
    json.dump({"args": vars(a), "labels": DEFECTS, "held_out_combinations": [combo_name(k) for k in held], "lco_seed": LCO_SEED,
               "n_train": {"wm": int(len(Xw)), "mwm": int(len(Xm)), "synthetic": n_syn}, "pos_weight": pw.numpy().round(2).tolist(),
               "log": log, "best": best}, open(f"{a.out}/train_log.json", "w"), indent=1)
