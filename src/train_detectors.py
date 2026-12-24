"""The four detectors behind the second check (fit_second_check.py): the shipped CNN architecture (9 classes) on the
52x52 grid, trained on the cases that are hard to tell apart.

The training lots are cut into 4 folds by lot. Detector k trains on the other three folds and scores fold k, so every
training wafer gets a score from a detector that never saw its lot. That is what lets the second check learn from the
121,070 training wafers and not only from the 25,945 validation wafers: scores a CNN gives its own training wafers are
over-confident and cannot be used.

Rows: every defect wafer; every good wafer the shipped CNN is unsure about (P(any defect) > 0.02); a random fifth of
the other good wafers, counted twice; 4,000 single-type or clean MixedWM38 training maps. Labels: cleaned v1
(clean_labels.py); excluded maps are left out. Validation and test lots are never trained on.

Needs data/P_all.npy (score_all.py). Usage: python train_detectors.py --fold 0   (0..3; about 40 min each on one core)
Writes models/final/detector_<k>.pt and data/detectors/fold_<k>.npz (class probabilities: pos = positions in the
training split, D = held-out fold, val = validation lots, mwm_tr / mwm_va = MixedWM38, mwm_used = maps trained on)."""
import argparse, os, time
import numpy as np, torch, torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from clean_labels import load_clean_wm
from ml_data import build
from wt_data import WaferData, to_tensor, augment, ROOT
from wt_model import Classifier

FOLDS = 4


def probs(model, X, bs=1024):
    model.eval()
    with torch.no_grad(): return torch.cat([torch.softmax(model(to_tensor(X[i:i + bs])), 1) for i in range(0, len(X), bs)]).numpy()


def main():
    p = argparse.ArgumentParser(); p.add_argument("--fold", type=int, required=True, choices=range(FOLDS)); p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--bs", type=int, default=256); p.add_argument("--lr", type=float, default=3e-3); a = p.parse_args()
    torch.set_num_threads(int(os.environ.get("NTHREADS", 1))); torch.manual_seed(a.fold); np.random.seed(a.fold)
    D = WaferData(); tr = D.split()["train"]; lot, y0 = D.lot[tr], D.y_all[tr]; R = build()
    clean, keep = load_clean_wm(); at = np.searchsorted(D.labeled_rows, tr); y, keep = clean[at], keep[at]
    fold = np.zeros(len(tr), int)
    for k, (_, ho) in enumerate(StratifiedGroupKFold(FOLDS, shuffle=True, random_state=20261224).split(y0, y0, lot)): fold[ho] = k
    use = keep & (fold != a.fold); p_def = 1 - np.load(f"{ROOT}/data/P_all.npy", mmap_mode="r")[tr, 0]
    rng = np.random.default_rng(0); hard = (y == 0) & (p_def > .02); easy = np.flatnonzero((y == 0) & ~hard & use)
    easy = rng.choice(easy, int(.2 * len(easy)), replace=False)
    idx = np.r_[np.flatnonzero((y > 0) & use), np.flatnonzero(hard & use), easy]
    assert not np.isin(lot[idx], lot[fold == a.fold]).any()
    mX, mY = R["mwm_train_X"], R["mwm_train_Y"]; one = np.flatnonzero(mY.sum(1) <= 1); one = rng.choice(one, 4000, replace=False)
    X = np.concatenate([R["wm_train_X"][idx], mX[one]]); t = np.r_[y[idx], np.where(mY[one].sum(1) > 0, 1 + mY[one].argmax(1), 0)]
    w = np.r_[np.ones(len(idx) - len(easy)), np.full(len(easy), 2.), np.ones(len(one))].astype(np.float32)
    # class weights: 1/sqrt(n) relative to "none", kept between 1.5 and 3 for the defect classes
    cw = 1 / np.sqrt(np.bincount(t, minlength=9)); cw = np.minimum(cw / cw[0], 3.); cw[1:] = np.maximum(cw[1:], 1.5); cw = torch.tensor(cw, dtype=torch.float32)
    model = Classifier(9); opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * int(np.ceil(len(X) / a.bs)))
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); perm = np.random.permutation(len(X)); tot = 0
        for i in range(0, len(X), a.bs):
            b = np.sort(perm[i:i + a.bs]); tb = torch.from_numpy(t[b]); wb = torch.from_numpy(w[b]) * cw[tb]
            loss = (F.cross_entropy(model(augment(to_tensor(X[b]))), tb, reduction="none") * wb).sum() / wb.sum()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(b)
        print({"epoch": ep, "loss": round(tot / len(X), 4), "sec": round(time.time() - t0, 1)}, flush=True)
    torch.save(model.state_dict(), f"{ROOT}/models/final/detector_{a.fold}.pt"); ho = np.flatnonzero(fold == a.fold)
    os.makedirs(f"{ROOT}/data/detectors", exist_ok=True)
    np.savez(f"{ROOT}/data/detectors/fold_{a.fold}.npz", pos=ho, D=probs(model, R["wm_train_X"][ho]), val=probs(model, R["wm_validation_X"]),
             mwm_tr=probs(model, mX), mwm_va=probs(model, R["mwm_validation_X"]), mwm_used=one)


if __name__ == "__main__": main()
