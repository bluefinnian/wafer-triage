"""Read the cleaned WM-811K labels (labels/wm811k_labels_clean_v1.csv, written by label_audit.py).

The file lists only maps whose label was looked at in the clean-up pass; every other labelled map keeps its original
label. Original labels are never edited: they stay in the source data and in data/wm/labelled32_meta.npz.
status:  keep     flagged, but the given label stands
         relabel  clean_label replaces the original label
         exclude  no trustworthy label: left out of training and of the cleaned test score"""
import csv, os
import numpy as np
from wt_data import ROOT, CLASSES

CLEAN_WM = f"{ROOT}/labels/wm811k_labels_clean_v1.csv"


def load_clean_wm(path=CLEAN_WM):
    """Returns (labels, keep): cleaned class ids and a usable-label mask, both in labelled order (172,950)."""
    y = np.load(f"{ROOT}/data/wm/labelled32_meta.npz")["label"].copy(); keep = np.ones(len(y), bool)
    with open(path) as f:
        for r in csv.DictReader(f):
            i = int(r["position"]); assert CLASSES[y[i]] == r["original_label"], f"position {i}: original label mismatch"
            if r["status"] == "relabel": y[i] = CLASSES.index(r["clean_label"])
            elif r["status"] == "exclude": keep[i] = False
    return y, keep
