"""Score the leave-combination-out type models (train_multilabel_lco.py) on the real MixedWM38 test maps.

Compared on the same test maps, split into the seven held-out combinations ("unseen") and all other combinations:
  shipped     models/final type models, which saw every combination in training (upper reference)
  lco_real    retrained without the held-out combinations, real maps only
  lco_synth   same plus synthetic maps (whose random mixtures include the held-out combinations, in generator style)
  lco_avg     lco_real and lco_synth averaged like the shipped setting (w = 0.85, four quarter turns)
Each model's per-type thresholds are set on its own validation maps (WM-811K + MixedWM38 with the held-out
combinations removed, best F1 per type), as for the shipped models. Test labels are the cleaned ones where given.

    python src/eval_multilabel_lco.py [--mwm-clean data/mixedwm38/labels_clean_v1.npz] -> reports/synth/eval_multilabel_lco.json"""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wt_data import to_tensor, ROOT
from wt_model import Classifier
from synth_wafer import DEFECTS
from eval_multilabel_lib import best_thr, macro9
from eval_multilabel_ensemble import paired
from train_multilabel_lco import held_out_combos, combo_key, combo_name, clean_wm, clean_mwm

W, VIEWS = 0.85, 4


def probs(path, X, views=VIEWS, bs=2048):
    m = Classifier(n_classes=8); m.load_state_dict(torch.load(path, weights_only=True)); m.eval()
    with torch.no_grad():
        return sum(torch.sigmoid(torch.cat([m(torch.rot90(to_tensor(X[i:i + bs]), k, (2, 3))) for i in range(0, len(X), bs)])).numpy()
                   for k in range(views)) / views


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--mwm-clean", default=""); a = p.parse_args()
    torch.set_num_threads(int(os.environ.get("NTHREADS", 4)))
    R = {**np.load(f"{ROOT}/data/wm/multilabel52_train.npz"), **np.load(f"{ROOT}/data/wm/multilabel52_validation.npz"),
         **np.load(f"{ROOT}/data/wm/multilabel52_test.npz")}
    held = held_out_combos(R["mwm_train_Y"])
    data = {}
    for s in ("validation", "test"):
        Yw, kw = clean_wm(R, s); Ym, km = clean_mwm(R, s, a.mwm_clean)
        km &= ~(R[f"mwm_{s}_X"] == 3).any((1, 2))
        data[s] = dict(wm_X=R[f"wm_{s}_X"][kw], wm_Y=Yw[kw].astype(bool), mwm_X=R[f"mwm_{s}_X"][km], mwm_Y=Ym[km].astype(bool))
    unseen_v = np.isin(combo_key(data["validation"]["mwm_Y"]), held)
    unseen = np.isin(combo_key(data["test"]["mwm_Y"]), held)
    paths = {"shipped_A": "models/final/multilabel.pt", "shipped_B": "models/final/multilabel_synth.pt",
             "lco_real": "models/lco/real_s0/model.pt", "lco_synth": "models/lco/synth_s0/model.pt"}
    P = {n: {f"{s}_{k}": probs(f"{ROOT}/{pth}", data[s][f"{k}_X"]) for s in data for k in ("wm", "mwm")} for n, pth in paths.items()}
    setups = {"shipped": ("shipped_A", "shipped_B", W), "lco_real": ("lco_real", None, 0.0),
              "lco_synth": ("lco_synth", None, 0.0), "lco_avg": ("lco_real", "lco_synth", W)}
    rows, vec = {}, {}
    for name, (ma, mb, w) in setups.items():
        mix = (lambda key: P[ma][key]) if mb is None else (lambda key: (1 - w) * P[ma][key] + w * P[mb][key])
        Yv = np.concatenate([data["validation"]["wm_Y"], data["validation"]["mwm_Y"][~unseen_v]])
        t = best_thr(Yv, np.concatenate([mix("validation_wm"), mix("validation_mwm")[~unseen_v]]))
        Yt = data["test"]["mwm_Y"]; ex = ((mix("test_mwm") >= t) == Yt).all(1)
        Yw = data["test"]["wm_Y"]; yt = np.where(Yw.any(1), 1 + Yw.argmax(1), 0); Pw = mix("test_wm"); over = Pw >= t
        wm_f1 = macro9(yt, np.where(over.any(1), 1 + np.argmax(np.where(over, Pw, -1), 1), 0))
        per = {combo_name(k): round(float(ex[combo_key(Yt) == k].mean()), 3) for k in held}
        missed = ((Yt & ~(mix("test_mwm") >= t)).any(1)[unseen]).mean(); extra = ((~Yt & (mix("test_mwm") >= t)).any(1)[unseen]).mean()
        rows[name] = dict(thresholds=dict(zip(DEFECTS, t.tolist())), unseen_combinations_exact=round(float(ex[unseen].mean()), 4),
                          unseen_missed_a_type=round(float(missed), 4), unseen_extra_type=round(float(extra), 4),
                          seen_combinations_exact=round(float(ex[~unseen].mean()), 4), wm811k_test_macro_f1_9class=round(float(wm_f1), 4),
                          unseen_by_combination=per)
        vec[name] = ex
        print(name, {k: v for k, v in rows[name].items() if k not in ("thresholds", "unseen_by_combination")}, flush=True)
    for name in ("lco_synth", "lco_avg"):
        rows[name]["vs_lco_real_unseen_exact"] = paired(vec["lco_real"][unseen], vec[name][unseen])
    rows["lco_avg"]["vs_shipped_unseen_exact"] = paired(vec["shipped"][unseen], vec["lco_avg"][unseen])
    out = {"note": __doc__.strip().splitlines()[0], "held_out_combinations": [combo_name(k) for k in held],
           "test_maps": {"unseen": int(unseen.sum()), "seen": int((~unseen).sum())},
           "mwm_labels": a.mwm_clean or "original", "wm_labels": "labels/wm811k_labels_clean_v1.csv", "w": W, "views": VIEWS, "results": rows}
    json.dump(out, open(f"{ROOT}/reports/synth/eval_multilabel_lco.json", "w"), indent=1)
