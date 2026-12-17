"""Ten training seeds of the single-label CNN: how much do the headline numbers move, and which seed to keep?

Every seed is trained with the same recipe (train_classifier.py, best epoch by validation macro-F1). For each seed
the whole no-reviewer system is rebuilt the way the shipped one was: temperature fitted on validation lots,
auto-accept threshold for 99% validation accuracy, CNN-only threshold for 1% validation misses, and the
second-stage checker fitted on validation lots (5-fold out-of-fold threshold for 1% misses). Test lots are only
scored, never used for a choice. MixedWM38 test-split single-defect and normal maps are an outside check.
The seed to keep is the one with the best VALIDATION macro-F1 (the same rule that picks the epoch).
Usage: python seed_study.py 0 1 2 ...   -> reports/seed_study.json"""
import sys, os, json, numpy as np, torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from wt_data import WaferData, to_tensor, CLASSES
from wt_model import Classifier
from wt_infer import resize32
from wt_shape import features
from ml_data import build
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); torch.set_num_threads(int(os.environ.get("NTHREADS", 4)))
D = WaferData(); S = D.split(); va, te = S["validation"], S["test"]; yv, yt = D.y_all[va], D.y_all[te]
z = np.load(f"{ROOT}/data/native/shape_feats.npz"); SF = np.full((len(D.y_all), z["F"].shape[1]), np.nan, np.float32); SF[z["row"]] = z["F"]
ORDER = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]   # ml_data label order
R = build(); Xm, Ym = R["mwm_test_X"], R["mwm_test_Y"]; nm = Ym.sum(1); keep = np.flatnonzero(nm <= 1)
ym = np.array([0 if nm[i] == 0 else CLASSES.index(ORDER[int(np.argmax(Ym[i]))]) for i in keep])
cache = f"{ROOT}/data/mwm_test_single_feats.npz"
if os.path.exists(cache): Fm = np.load(cache)["F"]
else: Fm = np.stack([features(Xm[i]) for i in keep]); np.savez(cache, F=Fm)
Xm32 = np.stack([resize32(Xm[i]) for i in keep])


def logits(m, X, bs=4096):
    with torch.no_grad(): return torch.cat([m(to_tensor(X[i:i + bs])) for i in range(0, len(X), bs)]).numpy()


def fit_T(lv, y):
    lt, t = torch.tensor(lv), torch.tensor(y); logT = torch.zeros(1, requires_grad=True); opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=200)
    def cl(): opt.zero_grad(); l = torch.nn.functional.cross_entropy(lt / logT.exp(), t); l.backward(); return l
    opt.step(cl); return float(logT.exp())


def sm(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def macro_f1(y, p):
    C = np.bincount(y * 9 + p, minlength=81).reshape(9, 9); tp = np.diag(C).astype(float)
    r = tp / np.maximum(C.sum(1), 1); pr = tp / np.maximum(C.sum(0), 1)
    return float(np.mean(np.where(r + pr > 0, 2 * r * pr / np.maximum(r + pr, 1e-12), 0)))


def ece(P, y, bins=15):
    c, ok = P.max(1), P.argmax(1) == y; e = 0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        s = (c > lo) & (c <= lo + 1 / bins)
        if s.any(): e += s.mean() * abs(ok[s].mean() - c[s].mean())
    return float(e)


def thr_for(isdef, score, target=0.01):
    sd = np.sort(score[isdef]); return float(sd[int(np.floor(target * len(sd)))])


def rates(isdef, called):
    return float((isdef & ~called).sum() / isdef.sum()), float((~isdef & called).sum() / (~isdef).sum())


mk = lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, random_state=0)
out = json.load(open(f"{ROOT}/reports/seed_study.json")) if os.path.exists(f"{ROOT}/reports/seed_study.json") else {"seeds": {}}
for s in sys.argv[1:]:
    path = f"{ROOT}/models/supervised_s{s}/model.pt"; m = Classifier(); m.load_state_dict(torch.load(path, weights_only=True)); m.eval()
    lv, lt = logits(m, D.maps[va]), logits(m, D.maps[te]); T = fit_T(lv, yv); Pv, Pt = sm(lv / T), sm(lt / T)
    r = {"val_macro_f1": macro_f1(yv, Pv.argmax(1)), "test_macro_f1": macro_f1(yt, Pt.argmax(1)), "temperature": T, "test_ece": ece(Pt, yt)}
    cv, okv = Pv.max(1), Pv.argmax(1) == yv; o = np.argsort(-cv); acc = np.cumsum(okv[o]) / np.arange(1, len(cv) + 1)
    ta = float(cv[o][np.flatnonzero(acc >= 0.99).max()]); ct = Pt.max(1)
    r.update(auto_coverage_test=float((ct >= ta).mean()), auto_accuracy_test=float((Pt.argmax(1) == yt)[ct >= ta].mean()))
    t1 = thr_for(yv > 0, 1 - Pv[:, 0]); r["cnn_only_test_miss"], r["cnn_only_test_false_alarm"] = rates(yt > 0, (1 - Pt[:, 0]) >= t1)
    Xv, Xt = np.hstack([Pv, SF[va]]), np.hstack([Pt, SF[te]]); oof = np.zeros(len(va))
    for tr, ho in GroupKFold(5).split(Xv, yv > 0, D.lot[va]): oof[ho] = mk().fit(Xv[tr], yv[tr] > 0).predict_proba(Xv[ho])[:, 1]
    tc = thr_for(yv > 0, oof); ck = mk().fit(Xv, yv > 0); st = ck.predict_proba(Xt)[:, 1]
    r["checker_test_miss"], r["checker_test_false_alarm"] = rates(yt > 0, st >= tc)
    Pm = sm(logits(m, Xm32) / T); sm_ = ck.predict_proba(np.hstack([Pm, Fm]))[:, 1] >= tc
    r["mwm_single_miss"] = float(((ym > 0) & ~sm_).sum() / (ym > 0).sum())
    r["mwm_edge_loc_miss"] = float((~sm_[ym == CLASSES.index("Edge-Loc")]).mean())
    out["seeds"][s] = r; print(s, {k: round(v, 4) for k, v in r.items()}, flush=True)
    json.dump(out, open(f"{ROOT}/reports/seed_study.json", "w"), indent=1)
seeds = out["seeds"]; keys = list(next(iter(seeds.values())).keys())
out["summary"] = {k: {"mean": float(np.mean([v[k] for v in seeds.values()])), "sd": float(np.std([v[k] for v in seeds.values()], ddof=1)) if len(seeds) > 1 else 0.0,
                      "min": float(min(v[k] for v in seeds.values())), "max": float(max(v[k] for v in seeds.values()))} for k in keys}
out["n_seeds"] = len(seeds); out["best_seed_by_val_macro_f1"] = max(seeds, key=lambda k: seeds[k]["val_macro_f1"])
json.dump(out, open(f"{ROOT}/reports/seed_study.json", "w"), indent=1); print("best by validation:", out["best_seed_by_val_macro_f1"])
