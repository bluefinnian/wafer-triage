"""Blind review sheets for the label clean-up pass. Every WM-811K map that confident learning flags with a suggested
class probability >= REVIEW_P is drawn at 52x52 with only its review number and its GIVEN label (the model's
suggestion is not shown, so the reviewer's call is an independent second opinion). Order is shuffled (seed 7).
The reviewer writes one call per number into reports/labels/visual_review_wm.json:
  "K"      the given label is right
  <class>  the map clearly shows another class (one of wt_data.CLASSES)
  "?"      no clear call (ambiguous, two patterns, or unreadable at this size)
Output: runs/review/sheet_XX.png and runs/review/order.npy (labelled positions in review order)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wt_data import ROOT, CLASSES
from label_audit_lib import load_wm_oof, confident_flags, sheet

REVIEW_P = 0.8; PER_SHEET = 40


def maps52():
    meta = np.load(f"{ROOT}/data/wm/labelled32_meta.npz"); where = {int(r): i for i, r in enumerate(meta["row"])}
    out = np.zeros((len(meta["row"]), 52, 52), np.uint8)
    for s in ("train", "validation", "test"):
        z = np.load(f"{ROOT}/data/wm/multilabel52_{s}.npz")
        for r, x in zip(z[f"wm_{s}_rows"], z[f"wm_{s}_X"]): out[where[int(r)]] = x
    return out


if __name__ == "__main__":
    y = np.load(f"{ROOT}/data/wm/labelled32_meta.npz")["label"]; P = load_wm_oof(); flag, sug, _ = confident_flags(P, y)
    review = np.flatnonzero(flag & (P[np.arange(len(y)), sug] >= REVIEW_P))
    order = np.random.default_rng(7).permutation(review); X = maps52()
    d = f"{ROOT}/runs/review"; os.makedirs(d, exist_ok=True); np.save(f"{d}/order.npy", order)
    for s in range(0, len(order), PER_SHEET):
        ix = order[s:s + PER_SHEET]
        sheet(X[ix], [f"#{s + k}  given: {CLASSES[y[i]]}" for k, i in enumerate(ix)], f"{d}/sheet_{s // PER_SHEET:02d}.png", cols=8)
    print(len(order), "maps on", int(np.ceil(len(order) / PER_SHEET)), "sheets")
