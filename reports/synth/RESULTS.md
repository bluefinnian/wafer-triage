# Synthetic wafer maps: what they show and whether they help

Date: 2026-12-18. Code: `src/synth_wafer.py`, `src/build_synth.py`, `src/train_synth.py`, `src/train_multilabel_synth.py`,
`src/eval_synth.py`, `src/eval_multilabel_synth.py`, `src/eval_pipeline_synth.py`. Numbers: `eval_models.json`,
`eval_multilabel.json`, `pipeline_eval.json`, `image_reader.json` in this folder.

## The sets

| Set | Seed | Maps | Use |
|---|---:|---:|---|
| train | 101 | 66,000 (6,000 per class + 12,000 mixtures of 2-4 types) | may be trained on |
| validation | 202 | 11,000 | not used for selection (WM-811K / MixedWM38 validation picks epochs and thresholds) |
| test | 9001 | 16,500 (1,500 per class + 3,000 mixtures) | **held out**: never trained on, never used for a threshold |
| stress | 9002 | 18,144 (9 classes x 7 noise x 6 strength x 4 grid sizes x 12) | **held out** |

Every map is drawn from geometric rules: no WM-811K or MixedWM38 data goes in, so the maps carry no third-party licence.
Grids 18 to 120 dies, die aspect 0.75 to 1.35, flats, 0 to 1.5 dies edge exclusion, ragged rims, uneven background
noise 0.3% to 12%, pattern strength 50% to 100% of dies in the pattern failing.

Caveat: the synthetic test set comes from the same generator as the synthetic training set, so a model trained on
synthetic maps scores well on it partly by having learned the generator. Only WM-811K and MixedWM38 decide whether
synthetic training helps real wafers.

## 1. Where the shipped tool breaks (models/final at public main b74afbd: seed-1 CNN, retrained checker)

Full no-reviewer pipeline (CNN + checker + multi-label type model, NumPy engine), native-resolution maps:

| | Synthetic test | WM-811K test (shipped numbers) |
|---|---:|---:|
| Defects missed | 5.2% | 0.8% |
| Good wafers flagged | 12.5% | 5.6% |
| Mixed wafers (2-4 types) with exactly the right types | 9.8% | (MixedWM38: 94.9%) |

`where_it_breaks.png`: detection falls off below about 35% pattern strength for Scratch, Edge-Ring, Edge-Loc and
Loc, worst at 3-10% background noise. Good wafers with almost no background fails (0.3%) and a tiny particle
cluster are flagged a third of the time. The type model barely transfers: it has learned MixedWM38's drawing style.

## 2. Does synthetic training help? 9-class CNN (32x32, same recipe as the shipped model)

Threshold for "defect" set on WM-811K validation for 1% misses; no temperature scaling.

| Model | WM-811K macro-F1 | WM-811K good flagged | MixedWM38 single-type right | Synthetic macro-F1 |
|---|---:|---:|---:|---:|
| real only, seed 0 | 0.814 | 22.3% | 67.7% | 0.731 |
| real only, seed 1 (= shipped) | 0.826 | 23.2% | 67.3% | 0.763 |
| real + synthetic, seed 0 | 0.812 | 26.7% | 54.1% | 0.920 |
| real + synthetic, seed 1 | 0.819 | 28.5% | 55.6% | 0.916 |
| synthetic pre-training, then real, seed 0 | 0.822 | 25.9% | 70.0% | 0.764 |

Mixing synthetic maps in makes the model worse on real data (macro-F1 -0.002 and -0.007 paired by seed, 4-5 points
more false alarms, 12 points worse on MixedWM38 types). Pre-training is within the 10-seed spread (sd about 0.005).
**No synthetic 9-class model is worth shipping.**

## 3. Multi-label type model (52x52, WM-811K + MixedWM38 [+ synthetic], seed 0)

| Model | WM-811K macro-F1 | MixedWM38 exact set | Synthetic exact set | Synthetic label F1 |
|---|---:|---:|---:|---:|
| shipped (no synthetic) | 0.818 | 94.9% | 38.9% | 0.63 |
| + synthetic training | 0.817 | 93.7% | 82.6% | 0.92 |

Adding synthetic maps doubles the exact-type rate on held-out synthetic wafers and costs 1.2 points on MixedWM38
(one seed each, so part of that may be noise). It is the only place synthetic data clearly changes behaviour; whether
that transfers to real fab wafers can only be checked on real mixed-defect maps from a fab.

## 3b. Shipped since: average of both type models (`eval_multilabel_ensemble.py`, `eval_multilabel_ensemble.json`)

The project owner kept the single type model because the synthetic-trained one lost 1.2 points on MixedWM38. Averaging
their probabilities avoids that trade. The weight on the synthetic-trained model (0.6) and the per-type thresholds were
chosen on validation sets only (WM-811K + MixedWM38 validation for thresholds; among weights whose MixedWM38 validation
exact-set rate stays within 0.2 points of the single model, the best synthetic-validation mixed exact, seed 202).

| Type model | WM-811K macro-F1 | MixedWM38 exact set | Synthetic exact set | Synthetic **mixed** exact |
|---|---:|---:|---:|---:|
| single model (before) | 0.818 | 94.9% | 38.9% | 9.8% |
| synthetic-trained alone | 0.817 | 93.7% | 82.6% | 45.8% |
| **average, w = 0.6 (shipped)** | **0.839** | **95.0%** | **70.1%** | **30.9%** |

Paired against the single model on the same maps: MixedWM38 exact +0.1 points [-0.2, +0.6]; synthetic mixed exact
+21.2 points [+19.6, +22.7]. Full no-reviewer pipeline on the synthetic test set (`pipeline_eval.json`): mixed wafers
named exactly 9.8% -> 30.9%, all wafers 46.1% -> 73.3%; misses and false alarms unchanged (the type models do not
decide defect or none). The synthetic test comes from the generator the second model trained on, so part of the gain is
learning the generator. One seed each.

Also tried, not shipped: fine-tuning the single model on real + synthetic maps at a low learning rate, with a term
keeping its outputs on real maps close to the old ones (`finetune_multilabel_synth.py`, `models/synth_exp/ml_ft_s0/`).
After 3 epochs WM-811K validation label-F1 fell 0.764 -> 0.733 and synthetic-validation mixed exact only reached 31%
(0.5 thresholds), so no epoch passed the rule fixed before training.

## 4. Picture reader (`image_reader.json`, 500 synthetic wafers rendered as pictures)

Die grid read exactly: raster exports 99%, PNG plots 91%, JPEG plots 81%. When the grid is right, 99% of dies are read
right. The upload page shows the read grid and lets the user set dies across/down or swap colours.
