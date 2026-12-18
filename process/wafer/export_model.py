"""Fit the shipped Wafer etch model on all 1,194 wafers and export it for the NumPy-only demo page.

Usage: python process/wafer/export_model.py <wafer_dir> <reports/process/wafer> <models/process>

- Model: the gradient-boosting model of train.py (same features, same settings), refit on all wafers.
- Threshold: the balanced-accuracy threshold on the run-grouped out-of-fold predictions saved by
  train.py (oof_gradient_boosting.npz), so the operating point quoted on the page is an honest,
  out-of-fold one. The refit model is slightly stronger than the fold models, not weaker.
- Demo wafers: the raw release has no licence, so no real wafer is shipped. The page's examples
  are synthetic: each is drawn from the average trace (and its spread) of a group of at least 3
  real wafers (normal, or one fault type), resampled to 64 points and stretched to the group's
  median length. Only these group averages leave the raw data.
Writes etch_np.npz (trees), etch_meta.json (threshold, metrics, sources) and etch_demo.npz.
"""
import collections, hashlib, json, sys
from pathlib import Path

import numpy as np
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parents[1]))
sys.path.insert(0, str(Path(__file__).parents[2] / "src"))
from load import load, SENSOR_NAMES
from train import MODELS, features
from common import SEED, best_ba_threshold, ber
from etch_np import features as np_features

PROFILE = 64


def resample(s, n):
    return np.interp(np.linspace(0, len(s) - 1, n), np.arange(len(s)), s)


def main():
    W = load(sys.argv[1]); rep = Path(sys.argv[2]); out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
    y = np.array([r["y"] for r in W]); faults = np.array([r["fault"] for r in W])
    X = features(W)
    Xnp = np.stack([np_features(r["series"]) for r in W])
    assert np.allclose(X, Xnp, rtol=0, atol=1e-6), "etch_np.features differs from train.features"

    oof = np.load(rep / "oof_gradient_boosting.npz")
    assert (oof["y"] == y).all()
    thr = float(best_ba_threshold(y, oof["p"]))
    pred = oof["p"] >= thr
    op = dict(abnormal_caught=f"{int(pred[y == 1].sum())}/{int((y == 1).sum())}",
              normal_flagged=f"{int(pred[y == 0].sum())}/{int((y == 0).sum())}",
              balanced_error=round(ber(y, pred.astype(int)), 4),
              by_fault={f: f"{int(pred[faults == f].sum())}/{int((faults == f).sum())}"
                        for f, _ in collections.Counter(faults[y == 1]).most_common()})

    clf = clone(MODELS["gradient_boosting"][1]).fit(X, y)
    assert clf.n_trees_per_iteration_ == 1 and clf.is_categorical_ is None
    nodes = [p[0].nodes for p in clf._predictors]
    sizes = [len(n) for n in nodes]; offs = np.cumsum([0] + sizes)[:-1]; cat = np.concatenate(nodes)
    np.savez(out / "etch_np.npz",
             tree_root=offs.astype(np.int64), feature=cat["feature_idx"].astype(np.int64),
             threshold=cat["num_threshold"].astype(np.float64), missing_left=cat["missing_go_to_left"].astype(bool),
             is_leaf=cat["is_leaf"].astype(bool),
             left=cat["left"].astype(np.int64) + np.repeat(offs, sizes),
             right=cat["right"].astype(np.int64) + np.repeat(offs, sizes),
             value=cat["value"].astype(np.float64), baseline=np.float64(clf._baseline_prediction.ravel()[0]),
             n_features=np.int64(clf.n_features_in_))

    # Normal band per sensor (mean, sd of the 64-point profile over all normal wafers).
    prof = np.array([[resample(s, PROFILE) for s in r["series"]] for r in W])   # (n, 6, 64)
    lens = np.array([len(r["series"][0]) for r in W])
    band_mean = prof[y == 0].mean(0); band_sd = prof[y == 0].std(0)

    # Synthetic demo wafers from group averages.
    rng = np.random.default_rng(SEED)
    groups = [("normal", y == 0)] + [(f, faults == f) for f, c in collections.Counter(faults[y == 1]).most_common() if c >= 3]
    demo_series, demo_names, demo_group = [], [], []
    per = {"normal": 4}
    for g, m in groups:
        mu = prof[m].mean(0); sd = prof[m].std(0); L = int(np.median(lens[m]))
        for k in range(per.get(g, 2)):
            s = mu + 0.3 * sd * rng.standard_normal(mu.shape)
            demo_series.append(np.stack([resample(row, L) for row in s]).astype(np.float32))
            demo_names.append(f"SYN-{g.replace(' ', '_').replace(',', '')}-{k + 1}"); demo_group.append(g)
    demo = {f"w{i:02d}": s for i, s in enumerate(demo_series)}
    np.savez(out / "etch_demo.npz", **demo)
    p_demo = clf.predict_proba(np.stack([np_features(list(s)) for s in demo_series]))[:, 1]

    res = json.load(open(rep / "results.json"))["schemes"]
    g = res["grouped_by_run"]["models"]; lk = res["LEAKED_shuffled"]["models"]
    meta = dict(
        model="HistGradientBoostingClassifier (process/wafer/train.py settings) refit on all 1,194 wafers",
        sensors=list(SENSOR_NAMES), threshold=thr,
        threshold_note="balanced-accuracy threshold on run-grouped out-of-fold scores",
        out_of_fold_at_threshold=op,
        out_of_fold_at_threshold_note="optimistic: the same out-of-fold scores chose the threshold",
        out_of_fold_fold_thresholds=dict(  # honest: each fold's threshold chosen on its training runs only
            abnormal_caught=f"{sum(int(v.split('/')[0]) for v in g['gradient_boosting']['recall_by_fault_at_chosen_threshold'].values())}/{int((y == 1).sum())}",
            normal_flagged=g["gradient_boosting"]["normal_flagged_at_chosen_threshold"],
            balanced_error=g["gradient_boosting"]["ber"]["value"]),
        grouped_by_run=dict(roc_auc=g["gradient_boosting"]["roc_auc"], logistic_roc_auc=g["logistic_l2"]["roc_auc"],
                            length_only_roc_auc=g["length_only_logistic"]["roc_auc"]),
        leaked_shuffled_roc_auc=lk["gradient_boosting"]["roc_auc"],
        normal_band=dict(points=PROFILE, mean=band_mean.round(4).tolist(), sd=band_sd.round(4).tolist()),
        demo=[dict(key=f"w{i:02d}", name=n, group=gr, model_score=round(float(p), 4))
              for i, (n, gr, p) in enumerate(zip(demo_names, demo_group, p_demo))],
        source="Olszewski, R. T. (2001), PhD thesis, CMU. Raw release states no licence; raw files are not redistributed.",
        npz_sha256=hashlib.sha256((out / "etch_np.npz").read_bytes()).hexdigest(),
        train_scores_sha256=hashlib.sha256(clf.predict_proba(X)[:, 1].round(10).tobytes()).hexdigest())
    (out / "etch_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("threshold", "out_of_fold_at_threshold")}, indent=1))
    print([(d["name"], d["model_score"]) for d in meta["demo"]])


if __name__ == "__main__":
    main()
