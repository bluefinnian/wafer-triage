"""Export the no-reviewer checkers (sklearn HistGradientBoostingClassifier: models/final/checker.pkl, and checker2.pkl
of the second check when there is one) to plain NumPy arrays, so the in-browser demo can run it without sklearn or pickle. Only numeric splits are supported.
Usage: python export_checker_numpy.py ../models/final        -> ../models/final/checker_np.npz, checker2_np.npz"""
import hashlib, json, os, pickle, sys
import numpy as np


def main(model_dir):
    nr = json.load(open(os.path.join(model_dir, "calibration.json")))["no_review"]
    for k in ("checker", "second_check"):
        if k in nr: export(model_dir, nr[k])


def export(model_dir, ck):
    raw = open(os.path.join(model_dir, ck["file"]), "rb").read()
    if hashlib.sha256(raw).hexdigest() != ck["sha256"]:
        raise ValueError("%s does not match the sha256 in calibration.json" % ck["file"])
    clf = pickle.loads(raw)
    assert clf.n_trees_per_iteration_ == 1 and clf.is_categorical_ is None and clf._preprocessor is None
    nodes = [p[0].nodes for p in clf._predictors]
    offs = np.cumsum([0] + [len(n) for n in nodes])[:-1]
    cat = np.concatenate(nodes)
    np.savez_compressed(os.path.join(model_dir, ck["file"][:-4] + "_np.npz"),
             tree_root=offs.astype(np.int64),
             feature=cat["feature_idx"].astype(np.int64), threshold=cat["num_threshold"].astype(np.float64),
             missing_left=cat["missing_go_to_left"].astype(bool), is_leaf=cat["is_leaf"].astype(bool),
             left=(cat["left"].astype(np.int64) + np.repeat(offs, [len(n) for n in nodes])),
             right=(cat["right"].astype(np.int64) + np.repeat(offs, [len(n) for n in nodes])),
             value=cat["value"].astype(np.float64), baseline=np.float64(clf._baseline_prediction.ravel()[0]),
             n_features=np.int64(clf.n_features_in_))


if __name__ == "__main__":
    main(sys.argv[1])
