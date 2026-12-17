# WM-811K data card

Analysis date: 2026-12-17. Written before any model was fitted.
Source and licence: see `data/SOURCE.md` (Kaggle copy, CC0 label, accepted by Finn).
Task framing (Finn's choice): 9-class triage, "none" included as a class.

## Scope

- Every one of the 811,457 maps was read (full scan, no prefix or sample). Numbers below are exact counts, not estimates.
- Maps were read one at a time from a memory-mapped `uint8` file (`data/maps.bin`); no dataframe of maps was built.
- Machine-readable numbers: `reports/datacard.json`. Code: `scripts/convert_lswmd.py`, `scripts/datacard.py`.

## Data dictionary

| Field | Meaning | Notes |
|---|---|---|
| wafer map | 2-D grid, one cell per die position | 0 = outside wafer, 1 = good die, 2 = failing die. No other values occur. |
| height, width | grid size in cells | varies by product; 632 distinct shapes |
| dieSize | dies on the wafer | equals the counted 1s + 2s on 100% of maps |
| lotName | lot id | 46,293 distinct (the Kaggle page says 46,393; we count 46,293) |
| waferIndex | slot of the wafer in its lot | 1 to 25 |
| failureType | label | 9 values or blank (unlabelled) |
| trianTestLabel | the original paper's split | Training 54,355, Test 118,595. **Not used**: we split by lot instead. |

Observational unit: one wafer. Wafers are nested in lots (up to 25 per lot), and wafers in one lot share process history, so they are not independent.

## 1. Maps per class

| Class | Maps | Share of labelled |
|---|---:|---:|
| none | 147,431 | 85.24% |
| Edge-Ring | 9,680 | 5.60% |
| Edge-Loc | 5,189 | 3.00% |
| Center | 4,294 | 2.48% |
| Loc | 3,593 | 2.08% |
| Scratch | 1,193 | 0.69% |
| Random | 866 | 0.50% |
| Donut | 555 | 0.32% |
| Near-full | 149 | 0.09% |
| **Labelled total** | **172,950** | |
| Unlabelled | 638,507 | |

Imbalance, most to least common:
- 9 classes: none / Near-full = 147,431 / 149 = **989 : 1**
- 8 defect classes only: Edge-Ring / Near-full = 9,680 / 149 = **65 : 1**

Consequence: always predicting "none" is right 85.2% of the time. Accuracy is not a useful headline; the baselines will lead with macro-F1 and per-class recall.

## 2. Map dimensions

Sizes vary a lot because the dataset mixes products with different die sizes. See `reports/dimensions.png`.

| | All 811,457 maps | 172,950 labelled maps |
|---|---|---|
| Distinct (height, width) shapes | 632 | 346 |
| Height: min / median / p95 / max | 6 / 36 / 88 / 300 | 15 / 33 / 51 / 212 |
| Width: min / median / p95 / max | 3 / 35 / 83 / 205 | 3 / 33 / 52 / 204 |
| Dies per wafer: min / median / p95 / max | 3 / 953 / 5,633 / 48,099 | 3 / 776 / 1,999 / 22,372 |
| Shapes needed to cover 50% / 90% of maps | 14 / 126 | 8 / 36 |
| Non-square maps | 84.8% | 86.8% |

Most common shapes (all maps): 32×29 (108,687), 25×27 (64,083), 49×39 (39,323), 26×26 (30,078), 30×34 (29,513).

Map size is not class-neutral. Median grid area by class: Center 675, Near-full 957, none 1,020, Edge-Loc 1,209, Loc 1,209, Random 1,400, Scratch 1,520, Donut 1,722, Edge-Ring 2,640. Size is therefore a product proxy that a model can use as a shortcut. It will be reported in the feature justification, and the grouped split keeps it from leaking across lots.

## 3. Lots

| | All maps | Labelled maps |
|---|---:|---:|
| Lots | 46,293 | 10,762 |
| Maps per lot: min / median / mean / max | 1 / 24 / 17.5 / 25 | 1 / 23 / 16.1 / 25 |
| Lots with exactly 25 maps | 21,762 | 4,415 (labelled maps) |
| Lots with exactly 1 map | 3,461 | 2,441 (one labelled map) |

How labels sit in lots:
- 4,685 lots are fully labelled and 6,077 are only partly labelled. Labelled and unlabelled maps share lots, so unlabelled maps from validation or test lots must never be used in training (this matters if self-training is tried later).
- 8,047 lots contain at least one defect label.
- 4,204 of the 10,762 labelled lots hold more than one class (2 classes: 2,727; 3: 1,110; 4: 309; 5 or more: 58). Patterns cluster by lot but are not lot-constant, which is exactly why a random split leaks.

## 4. Empty and nearly empty labelled maps

No labelled map lacks dies (every one has at least one good or failing die). Failing-die counts:

| Class | Maps | 0 failing dies | ≤ 5 failing dies | < 1% of dies failing | Median failing share |
|---|---:|---:|---:|---:|---:|
| none | 147,431 | 1 | 2 | 43 | 9.8% |
| Center | 4,294 | 0 | 0 | 1 | 25.0% |
| Donut | 555 | 0 | 0 | 0 | 25.8% |
| Edge-Loc | 5,189 | 0 | 0 | 0 | 15.6% |
| Edge-Ring | 9,680 | 0 | 0 | 0 | 14.0% |
| Loc | 3,593 | 0 | 2 | 46 | 14.2% |
| Near-full | 149 | 0 | 0 | 0 | 87.8% |
| Random | 866 | 0 | 0 | 0 | 47.7% |
| Scratch | 1,193 | 0 | 0 | 5 | 9.2% |

So truly empty labelled maps are essentially absent (1 map). 95 labelled maps have under 1% failing dies; the 52 of those with a defect label (mostly Loc) are worth a look as possible label noise, but they are kept: EDA flags are not deletion rules. Note that "none" maps are not clean: their median failing share is 9.8%. "none" means no spatial pattern, not no failures, so defect density alone will not separate "none" from the patterns.

## 5. Example maps

`reports/examples_per_class.png`: 8 maps per class, drawn uniformly at random within each class with seed 811 (row ids in `reports/examples_rows.json`, on the Mac). Blue = good die, red = failing die; each tile is titled with its grid size and failing-die count.

What the figure shows, by eye (exploratory only): Edge-Ring and Near-full look distinctive. Loc, Edge-Loc and Scratch can be faint against random background failures. Several Donut and Random examples are hard to tell from Near-full or Center.

## Limitations

- Labels come from the original release; their protocol and annotator agreement are not documented on the source page.
- Lot ids are taken as given. We cannot check whether one lot id was reused across products or years.
- Everything above is descriptive. No hypothesis was tested.
