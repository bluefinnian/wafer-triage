"""Why SECOM fails under a time split: drift and time-clustered fails. Run train.py first.

Usage: python process/secom/drift.py <secom_dir> <reports/process/secom>

Five checks, each answering "is the shuffled-CV signal really about the sensors, or about time?":
1. Time alone: a model given only the timestamp, scored with shuffled CV like the UCI baselines.
2. Fails come in bursts: chance the next unit fails given this one failed, vs the base rate.
3. The sensors know what week it is: a classifier telling the first half of the period from the
   second half (adversarial validation). AUC near 1 = the inputs themselves shift over time.
4. Which sensors matter changes: per-sensor pass/fail effect size in the first vs second half,
   and the overlap of each time fold's top-20 logistic sensors.
5. Blocked CV: test on one of 20 contiguous time blocks (about 4.5 days), train on the rest minus a
   gap of k hours either side. If AUC falls as soon as near-in-time units leave training, the
   shuffled-CV signal comes from time neighbours, not from sensor patterns that generalise.
Writes drift.json and drift.png.
"""
import json, sys, warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, cross_val_predict

sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parents[1]))
from load import load
from train import MODELS
from common import SEED


def boot_ci(y, p, n=1000):
    rng = np.random.default_rng(SEED); v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            v.append(roc_auc_score(y[i], p[i]))
    return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]


def main():
    X, y, t = load(sys.argv[1]); out = Path(sys.argv[2])
    hours = (t - t[0]).astype("timedelta64[s]").astype(np.float64) / 3600
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    res = {"note": __doc__.strip().splitlines()[0]}

    # 1. time alone, shuffled CV
    gb_t = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, class_weight="balanced",
                                          l2_regularization=1.0, random_state=SEED)
    p_time = cross_val_predict(gb_t, hours[:, None], y, cv=skf, method="predict_proba")[:, 1]
    p_time_ts = np.full(len(y), np.nan)
    for tr, te in TimeSeriesSplit(5).split(X):
        p_time_ts[te] = clone(gb_t).fit(hours[tr, None], y[tr]).predict_proba(hours[te, None])[:, 1]
    ok = ~np.isnan(p_time_ts)
    res["time_only"] = dict(
        shuffled_cv_auc=round(roc_auc_score(y, p_time), 3), shuffled_cv_ci95=boot_ci(y, p_time),
        time_split_auc=round(roc_auc_score(y[ok], p_time_ts[ok]), 3),
        sensors_shuffled_cv_auc_from_train_py=None)
    r = json.load(open(out / "results.json"))["schemes"]
    res["time_only"]["sensors_shuffled_cv_auc_from_train_py"] = r["LEAKED_shuffled"]["models"]["gradient_boosting"]["roc_auc"]["value"]
    res["time_only"]["sensors_time_split_auc_from_train_py"] = r["time_ordered"]["models"]["logistic_l2"]["roc_auc"]["value"]

    # 2. bursts
    prev = y[:-1]; nxt = y[1:]
    res["bursts"] = dict(base_fail_rate=round(float(y.mean()), 4),
                         p_fail_after_fail=round(float(nxt[prev == 1].mean()), 4),
                         p_fail_after_pass=round(float(nxt[prev == 0].mean()), 4),
                         fails_within_24h_of_another_fail=round(float(np.mean(
                             [np.any((np.abs(hours[y == 1] - h) <= 24) & (np.abs(hours[y == 1] - h) > 0))
                              for h in hours[y == 1]])), 3))
    rng = np.random.default_rng(SEED); perm = []
    for _ in range(1000):
        yy = rng.permutation(y); perm.append(yy[1:][yy[:-1] == 1].mean())
    res["bursts"]["p_fail_after_fail_if_order_random_95pct"] = round(float(np.percentile(perm, 95)), 4)

    # 3. adversarial validation: first half vs second half of the period (by unit order)
    half = (np.arange(len(y)) >= len(y) // 2).astype(int)
    p_half = cross_val_predict(clone(MODELS["gradient_boosting"]), X, half, cv=skf, method="predict_proba")[:, 1]
    res["adversarial_first_vs_second_half_auc"] = round(roc_auc_score(half, p_half), 3)
    # per-sensor shift: KS-like standardised mean difference between halves (on columns kept by DropSparse)
    keep = clone(MODELS["logistic_l2"][0]).fit(X).keep_
    Xk = X[:, keep]
    def smd(a, b):
        with np.errstate(all="ignore"):
            return (np.nanmean(a, 0) - np.nanmean(b, 0)) / np.sqrt(0.5 * (np.nanvar(a, 0) + np.nanvar(b, 0)))
    shift = np.abs(np.nan_to_num(smd(Xk[half == 1], Xk[half == 0])))
    res["sensors_shifted_over_half_sd_between_halves"] = f"{int((shift > 0.5).sum())}/{int(keep.sum())}"
    miss_first = np.isnan(X[half == 0]).mean(0); miss_second = np.isnan(X[half == 1]).mean(0)
    res["sensors_whose_missing_share_moves_over_20pts"] = int((np.abs(miss_first - miss_second) > 0.2).sum())

    # 4. effect sizes per half, top-feature overlap across time folds
    e1 = np.nan_to_num(smd(Xk[(half == 0) & (y == 1)], Xk[(half == 0) & (y == 0)]))
    e2 = np.nan_to_num(smd(Xk[(half == 1) & (y == 1)], Xk[(half == 1) & (y == 0)]))
    top1 = set(np.argsort(-np.abs(e1))[:20]); top2 = set(np.argsort(-np.abs(e2))[:20])
    res["effect_size_first_vs_second_half"] = dict(
        correlation=round(float(np.corrcoef(e1, e2)[0, 1]), 3),
        top20_overlap=len(top1 & top2),
        sign_flips_among_first_half_top20=int(sum(np.sign(e1[i]) != np.sign(e2[i]) for i in top1)))
    tops = []
    for tr, _ in TimeSeriesSplit(5).split(X):
        lr = clone(MODELS["logistic_l2"]).fit(X[tr], y[tr])
        cols = np.flatnonzero(lr[0].keep_); c = lr[-1].coef_[0]
        tops.append(set(cols[np.argsort(-np.abs(c))[:20]].tolist()))
    res["top20_logistic_overlap_between_consecutive_time_folds"] = [len(a & b) for a, b in zip(tops, tops[1:])]

    # 5. blocked CV: 20 contiguous time blocks; test on one, train on all others except units
    #    within +/- k hours of the block. Shuffled CV is the "none" reference.
    p0 = cross_val_predict(clone(MODELS["gradient_boosting"]), X, y, cv=skf, method="predict_proba")[:, 1]
    buf = {"shuffled": dict(auc=round(roc_auc_score(y, p0), 3), mean_train_units=int(len(y) * 0.8))}
    blocks = np.array_split(np.arange(len(y)), 20)
    for k in (0, 24, 72):
        p = np.zeros(len(y)); ntr = []
        for te in blocks:
            lo, hi = hours[te[0]] - k, hours[te[-1]] + k
            tr = np.flatnonzero((hours < lo) | (hours > hi))
            ntr.append(len(tr))
            p[te] = clone(MODELS["gradient_boosting"]).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        buf[f"blocked_gap_{k}h"] = dict(auc=round(roc_auc_score(y, p), 3), ci95=boot_ci(y, p), mean_train_units=int(np.mean(ntr)))
        print("blocked gap", k, buf[f"blocked_gap_{k}h"], flush=True)
    res["blocked_cv_gradient_boosting"] = buf

    # weekly fail rate for the figure
    week = (hours // 168).astype(int)
    wk = [(int(w), int((week == w).sum()), int(y[week == w].sum())) for w in np.unique(week)]
    res["weekly"] = [dict(week=w, units=n, fails=f) for w, n, f in wk]
    (out / "drift.json").write_text(json.dumps(res, indent=1))

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    w = np.array(wk)
    ax[0].bar(w[:, 0], w[:, 2] / np.maximum(w[:, 1], 1) * 100, color="#c0392b")
    ax[0].axhline(100 * y.mean(), color="k", lw=0.8, ls="--"); ax[0].set_xlabel("week since 19 Jul 2008")
    ax[0].set_ylabel("% of units failing"); ax[0].set_title("Fail rate by week")
    ax[1].scatter(e1, e2, s=6, color="#7fa7d9"); ax[1].axhline(0, color="k", lw=0.5); ax[1].axvline(0, color="k", lw=0.5)
    ax[1].set_xlabel("fail-vs-pass effect, first half"); ax[1].set_ylabel("same sensor, second half")
    ax[1].set_title("Sensor effects don't carry over (r = %.2f)" % res["effect_size_first_vs_second_half"]["correlation"])
    ks = list(buf); ax[2].plot(range(len(ks)), [buf[k]["auc"] for k in ks], "o-", color="#c0392b", label="cross-validation (future units allowed in training)")
    ax[2].axhline(res["time_only"]["sensors_time_split_auc_from_train_py"], color="#2c3e50", ls="--", label="time split (train on earlier)")
    ax[2].axhline(0.5, color="grey", lw=0.6)
    ax[2].set_xticks(range(len(ks))); ax[2].set_xticklabels(["shuffled", "4-day blocks", "+24 h gap", "+72 h gap"], fontsize=8); ax[2].set_xlabel("how far training units are kept from test units")
    ax[2].set_ylabel("ROC AUC"); ax[2].set_title("Shuffled-CV signal comes from nearby units"); ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "drift.png", dpi=130)
    print(json.dumps({k: v for k, v in res.items() if k != "weekly"}, indent=1))


if __name__ == "__main__":
    main()
