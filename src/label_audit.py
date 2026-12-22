"""Label clean-up pass for WM-811K: writes labels/wm811k_labels_clean_v1.csv and reports/labels/label_audit.json.
Original labels are not touched (they stay in the source data); the CSV lists only maps whose label was looked at.

Evidence per map:
 1. Out-of-fold model (label_audit_oof.py): 5 lot-grouped folds over all labelled maps, so no map is scored by a model
    that saw its lot. Confident learning (label_audit_lib.confident_flags) flags maps whose given label is unlikely and
    another class is confidently likely.
 2. Blind visual review (label_review_sheets.py -> reports/labels/visual_review_wm.json) of every flag whose suggested
    class has probability >= 0.8. The reviewer saw the given label but not the model's suggestion.
 3. Exact duplicates (identical 52x52 maps) that carry different labels.

Decision rule (fixed before looking at the outcome counts):
   review says the given label is right ............................... keep
   review names the same class as the model ........................... relabel to that class
   review names a third class, or no clear call ........................ exclude (no two sources agree on a label)
   flagged with suggested-class probability < 0.8 (not reviewed) ....... keep (model alone is not enough to override)
   identical map elsewhere with a different label ...................... exclude"""
import csv, hashlib, json, os, sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wt_data import ROOT, CLASSES
from label_audit_lib import load_wm_oof, confident_flags
from label_review_sheets import REVIEW_P, maps52
from clean_labels import CLEAN_WM

meta = np.load(f"{ROOT}/data/wm/labelled32_meta.npz"); y, rows, lots = meta["label"], meta["row"], meta["lot"]
P = load_wm_oof(); flag, sug, t = confident_flags(P, y); ps = P[np.arange(len(y)), sug]
rev = {c["position"]: c["call"] for c in json.load(open(f"{ROOT}/reports/labels/visual_review_wm.json"))["calls"]}
X = maps52(); groups = defaultdict(list)
for i, x in enumerate(X): groups[hashlib.md5(x.tobytes()).hexdigest()].append(i)
dup_conflict = {i for g in groups.values() if len(set(y[g])) > 1 for i in g}

recs = {}
for i in np.flatnonzero(flag):
    r = {"position": int(i), "row": int(rows[i]), "lot": str(lots[i]), "original_label": CLASSES[y[i]], "oof_suggested": CLASSES[sug[i]],
         "oof_p_suggested": round(float(ps[i]), 4), "oof_p_original": round(float(P[i, y[i]]), 4), "review_call": "", "reason": ""}
    if ps[i] < REVIEW_P:
        r.update(status="keep", clean_label=r["original_label"], reason="low-confidence flag, not reviewed")
    else:
        c = rev[int(i)]; r["review_call"] = c
        if c == "K": r.update(status="keep", clean_label=r["original_label"], reason="review: given label right")
        elif c == r["oof_suggested"]: r.update(status="relabel", clean_label=c, reason="model and review agree")
        else: r.update(status="exclude", clean_label="", reason="review unclear" if c == "?" else "review names a third class")
    recs[int(i)] = r
for i in dup_conflict:
    r = recs.get(i) or {"position": i, "row": int(rows[i]), "lot": str(lots[i]), "original_label": CLASSES[y[i]], "oof_suggested": CLASSES[sug[i]],
                        "oof_p_suggested": round(float(ps[i]), 4), "oof_p_original": round(float(P[i, y[i]]), 4), "review_call": ""}
    r.update(status="exclude", clean_label="", reason="identical map elsewhere carries a different label"); recs[i] = r

os.makedirs(os.path.dirname(CLEAN_WM), exist_ok=True)
cols = ["position", "row", "lot", "original_label", "status", "clean_label", "reason", "oof_suggested", "oof_p_suggested", "oof_p_original", "review_call"]
with open(CLEAN_WM, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
    for i in sorted(recs): w.writerow(recs[i])

# --- summary and "how much of the remaining error came from bad labels" (shipped CNN on test lots) ---
from clean_labels import load_clean_wm
yc, keep = load_clean_wm(); split = {k: np.loadtxt(f"{ROOT}/data/wm/grouped_by_lot/{k}.txt", dtype=int) for k in ("train", "validation", "test")}
part = np.empty(len(y), object)
for k, v in split.items(): part[v] = k
st = Counter((r["status"], part[r["position"]]) for r in recs.values())
z = np.load(f"{ROOT}/reports/eval/test_outputs_supervised.npz"); pos_of_row = {int(r): k for k, r in enumerate(rows)}
te = np.array([pos_of_row[int(r)] for r in z["rows"]]); assert (y[te] == z["y"]).all()
Pt = np.exp(z["logits"] / z["T"]); Pt /= Pt.sum(1, keepdims=True); pred = Pt.argmax(1)
cal = json.load(open(f"{ROOT}/models/final/calibration.json")); thr = cal["no_review"]["defect_threshold"]


def mf1(yy, pp):
    C = np.bincount(yy * 9 + pp, minlength=81).reshape(9, 9); tp = np.diag(C).astype(float)
    r = tp / np.maximum(C.sum(1), 1); pr = tp / np.maximum(C.sum(0), 1)
    return float(np.mean(np.where(r + pr > 0, 2 * r * pr / np.maximum(r + pr, 1e-12), 0)))


yo, ycl, kt = y[te], yc[te], keep[te]; wrong = pred != yo; called = (1 - Pt[:, 0]) >= thr
miss_o = (yo > 0) & ~called; fa_o = (yo == 0) & called
miss_c = (ycl > 0) & ~called & kt; fa_c = (ycl == 0) & called & kt
summary = {
    "rule": __doc__.split("Decision rule")[1].strip(),
    "labelled_maps": int(len(y)), "oof_macro_f1": mf1(y, P.argmax(1)), "confident_learning_thresholds": dict(zip(CLASSES, np.round(t, 3).tolist())),
    "flagged": int(flag.sum()), "reviewed": int((flag & (ps >= REVIEW_P)).sum()), "identical_map_label_conflicts": len(dup_conflict),
    "review_calls": dict(Counter(rev.values())),
    "status_by_split": {f"{s}/{p}": n for (s, p), n in sorted(st.items())},
    "relabel_pairs": dict(Counter(f"{r['original_label']} -> {r['clean_label']}" for r in recs.values() if r["status"] == "relabel").most_common()),
    "exclude_by_original": dict(Counter(r["original_label"] for r in recs.values() if r["status"] == "exclude").most_common()),
    "review_agreement_with_model": {"same_class_as_model": sum(r["status"] == "relabel" for r in recs.values()),
                                    "keeps_given_label": sum(r["review_call"] == "K" for r in recs.values()),
                                    "third_class": sum(r["reason"] == "review names a third class" for r in recs.values()),
                                    "unclear": sum(r["review_call"] == "?" for r in recs.values())},
    "shipped_cnn_on_test": {
        "test_maps": int(len(te)), "errors_original_labels": int(wrong.sum()),
        "errors_on_relabelled_maps_where_model_matches_new_label": int((wrong & (yc[te] != yo) & (pred == ycl)).sum()),
        "errors_on_excluded_maps": int((wrong & ~kt).sum()),
        "errors_remaining_on_cleaned_labels": int(((pred != ycl) & kt).sum()),
        "macro_f1_original": mf1(yo, pred), "macro_f1_cleaned": mf1(ycl[kt], pred[kt]),
        "no_review_cnn_threshold": thr,
        "missed_defects_original": int(miss_o.sum()), "miss_rate_original": float(miss_o.sum() / (yo > 0).sum()),
        "missed_defects_cleaned": int(miss_c.sum()), "miss_rate_cleaned": float(miss_c.sum() / ((ycl > 0) & kt).sum()),
        "good_flagged_original": float(fa_o.sum() / (yo == 0).sum()), "good_flagged_cleaned": float(fa_c.sum() / ((ycl == 0) & kt).sum())}}
os.makedirs(f"{ROOT}/reports/labels", exist_ok=True)
json.dump(summary, open(f"{ROOT}/reports/labels/label_audit.json", "w"), indent=1); print(json.dumps({k: v for k, v in summary.items() if k != "rule"}, indent=1))
