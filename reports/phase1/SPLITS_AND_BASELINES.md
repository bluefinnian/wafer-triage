# WM-811K splits and baselines (9 classes, "none" included)

Date: 2026-12-17. Written after `DATA_CARD.md`. Seed 20261217 throughout.
Scripts: `scripts/make_splits.py`, `scripts/features.py`, `scripts/baselines.py`, `scripts/leak_probe.py`.
Numbers: `splits/split_report.json`, `reports/baselines.json`, `reports/leak_probe_1nn.json`.

## Step 3: the split

**Grouped by lot** (`splits/grouped_by_lot/{train,validation,test}.txt`). StratifiedGroupKFold with 20 folds over lot ids. Folds 0 to 13 are train, 14 to 16 validation, 17 to 19 test. Every lot sits in exactly one split; the overlap check found 0 shared lots for each of the three pairs.

| Split | Maps | Lots | none | Center | Donut | Edge-Loc | Edge-Ring | Loc | Near-full | Random | Scratch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 121,070 | 7,530 | 103,209 (85.25%) | 3,005 (2.48%) | 389 (0.32%) | 3,631 (3.00%) | 6,776 (5.60%) | 2,515 (2.08%) | 105 (0.09%) | 605 (0.50%) | 835 (0.69%) |
| validation | 25,945 | 1,616 | 22,116 (85.24%) | 644 (2.48%) | 83 (0.32%) | 779 (3.00%) | 1,452 (5.60%) | 539 (2.08%) | 22 (0.08%) | 131 (0.50%) | 179 (0.69%) |
| test | 25,935 | 1,616 | 22,106 (85.24%) | 645 (2.49%) | 83 (0.32%) | 779 (3.00%) | 1,452 (5.60%) | 539 (2.08%) | 22 (0.08%) | 130 (0.50%) | 179 (0.69%) |

Class shares match within 0.01 points across the three splits. The rare classes are thin in test: Near-full has 22 maps and Donut 83, so their per-class numbers are noisy.

**LEAKED random split** (`splits/LEAKED_random_rows/`). Rows are split at random, stratified by class, in the same 70/15/15 proportions. In this split, 98.4% of test maps have a lot-mate in train, and 7,386 lots appear in both train and test. It exists only to measure the leak. Never report it as a result.

Index files hold row numbers 0 to 172,949 into `labeled_index.npz`. Its `row` column maps each one back to the full 811,457-map arrays.

## Step 4: baselines on the grouped test split

Test set: 25,935 maps from 1,616 lots. 95% CIs come from a percentile bootstrap that resamples whole test lots (2,000 resamples). Maps in a lot are correlated, so resampling single maps would make the intervals too narrow.

| Model | Macro-F1 | Balanced accuracy | Accuracy |
|---|---|---|---|
| Majority class (always "none") | 0.102 [0.101, 0.103] | 0.111 [0.111, 0.111] | 0.852 [0.836, 0.866] |
| Logistic regression, 10 features | **0.691 [0.664, 0.712]** | **0.871 [0.855, 0.885]** | 0.886 [0.879, 0.892] |

Logistic regression setup: multinomial, StandardScaler fitted on train only, `class_weight="balanced"`. C was picked from {0.001, 0.01, 0.1, 1, 10, 100} by validation macro-F1 and came out at 0.1. The test set was scored once.

Per class on the grouped test split (recall, then F1; 95% lot-bootstrap CI):

| Class | Test maps | Recall | F1 |
|---|---:|---|---|
| none | 22,106 | 0.892 [0.885, 0.899] | 0.941 [0.938, 0.945] |
| Center | 645 | 0.901 [0.866, 0.934] | 0.739 [0.691, 0.778] |
| Donut | 83 | 0.892 [0.790, 0.959] | 0.622 [0.503, 0.711] |
| Edge-Loc | 779 | 0.746 [0.708, 0.782] | 0.562 [0.526, 0.599] |
| Edge-Ring | 1,452 | 0.925 [0.886, 0.952] | 0.938 [0.913, 0.957] |
| Loc | 539 | 0.692 [0.640, 0.742] | 0.479 [0.432, 0.520] |
| Near-full | 22 | 1.000 (22/22; Wilson 95% lower bound 0.85) | 1.000 |
| Random | 130 | 0.969 [0.923, 0.993] | 0.708 [0.500, 0.835] |
| Scratch | 179 | 0.827 [0.770, 0.885] | 0.231 [0.196, 0.269] |

Reading it: the balanced weights buy high recall on the rare patterns, and the cost lands on precision. About 10.8% of "none" wafers get flagged as some pattern: 2,386 of 22,106, of which 826 are called Scratch, 580 Edge-Loc and 541 Loc. That is why Scratch, Loc and Edge-Loc have low F1. The bootstrap gives a degenerate interval for Near-full's 22/22, so the Wilson bound is shown instead.

### The leaked baseline

| Same logistic regression, scored on | Macro-F1 (95% lot-bootstrap CI) |
|---|---|
| Grouped test (honest) | 0.691 [0.664, 0.712] |
| **LEAKED random test** | **0.684 [0.669, 0.699]** |

**This is the leaked baseline.** It is not what we expected: it is not higher than the honest score. The two intervals overlap almost entirely, and validation chose C = 10 here against 0.1 on the grouped split. To check whether a model that memorises could exploit the shared lots, I ran a 1-nearest-neighbour model on the same features as an extra probe (not one of the requested baselines). It also shows no gap: 0.776 [0.751, 0.792] grouped against 0.780 [0.765, 0.795] leaked.

So for these 10 summary features, wafers from the same lot are not close enough in feature space for lot overlap to inflate the score in a way we can measure. That does not make the random split safe. A model on raw maps, such as a CNN, sees far more lot-specific detail (product grid size, background failure texture), and that is where this leak is usually reported. The grouped split stays the evaluation split. Re-run this leaked-vs-grouped comparison for every model with more capacity.

## The 10 features and why

Die positions are cells with value 1 or 2. The wafer centre is their centroid, and radius is normalised per axis so that r = 1 at the edge on non-square grids.

1. **Defect density**: failing dies over all dies.
2. **Radial position**: mean normalised radius of failing dies.
3. **Edge fraction**: share of failing dies with r > 0.85.
4. **Cluster count**: log(1 + number of 8-connected failing clusters with at least 5 dies).
5. **Elongation**: 1 − sqrt(λmin/λmax) of the largest cluster's coordinate covariance (Scratch is long and thin).
6. **Largest-cluster share**: largest cluster size over failing dies. It separates one concentrated blob (Center, Loc) from scattered failures (Random, none).
7. **Centre fraction**: share of failing dies with r < 0.30. High for Center, low for Donut's empty middle.
8. **Radial spread**: standard deviation of failing-die radius. Rings and donuts sit in a narrow radial band.
9. **Angular concentration**: mean resultant length of failing-die angles. It is high when failures sit on one side (Loc, Edge-Loc) and near 0 for a full ring (Edge-Ring).
10. **Neighbour lift**: share of a failing die's on-wafer neighbours that also fail, minus density. It measures clumping beyond chance and is near 0 for Random.

Grid size and die count were left out on purpose. The data card shows that grid area differs strongly by class (median 675 cells for Center against 2,640 for Edge-Ring), so it would act as a product shortcut rather than a pattern feature.

## Limits

- One fixed grouped split; no repeated-split variance.
- The CIs cover test-set sampling only, not variation from refitting the model.
- Labels are taken as given (see the data card on 52 near-empty maps with defect labels).
