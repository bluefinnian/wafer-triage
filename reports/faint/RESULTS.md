# Retraining to catch faint defects: result (2026-12-19/20)

**Outcome: no retrained model beats the shipped one, so the shipped model stays.** Adding synthetic faint maps made
real-data accuracy worse, so per the project rule we stay with real data. The real-data-only arms (cleaned labels, or
real maps made fainter) did not help either.

"Faint" means a defect where only part of the dies in the pattern fail. Code: `src/train_faint.py`,
`src/build_faint_synth.py`, `src/eval_faint.py`; numbers in `eval_cnn.json`.

## Setup

All arms use the shipped recipe (32x32 CNN, 12 epochs, best epoch by WM-811K validation macro-F1). They train on the
cleaned WM-811K labels v1 (`reports/labels/LABEL_CLEANUP.md`), two seeds each. Each model gets its own temperature, and
its "defect" threshold is set on validation for 1% missed defects. Everything below is on held-out sets only, scored at
the first stage of the no-reviewer pipeline (CNN alone, before the checker).

* **real only**: cleaned labels, nothing else.
* **real + made fainter**: half of the training maps get a random 0-65% of their failing dies switched off, plus 0-4%
  background fails. The label is kept.
* **real + faint synthetic**: 25,000 extra generated maps (seed 303), with patterns at 15-50% fill and some good wafers.

## Results (seed 0 / seed 1)

| Model | WM-811K macro-F1 (cleaned labels) | WM-811K defects missed | WM-811K good wafers flagged | WM-811K faintest quarter missed | MixedWM38 good wafers flagged | MixedWM38 single type right | Synthetic faint (fill <= 35%) missed | Synthetic good flagged |
|---|---|---|---|---|---|---|---|---|
| **shipped (seed 1, original labels)** | **0.845** | **0.39%** | **24.2%** | **0.8%** | **3.5%** | **61.0%** | **33.8%** | **36.2%** |
| real only | 0.839 / 0.832 | 0.45% / 0.39% | 23.8% / 26.9% | 0.4% / 0.6% | 7.0% / 14.0% | 61.7% / 62.2% | 34.2% / 29.2% | 38.9% / 45.1% |
| real + made fainter | 0.773 / 0.771 | 0.81% / 0.63% | 27.6% / 28.0% | 0.9% / 0.9% | 100% / 95% | 56.1% / 58.0% | 20.9% / 22.9% | 58.6% / 56.5% |
| real + faint synthetic | 0.798 / 0.828 | 0.47% / 0.71% | 31.9% / 32.4% | 0.6% / 0.9% | 100% / 100% | 52.2% / 57.6% | 0.1% / 0.1% | 99.9% / 99.9% |

(Seed 0 of the faint-synthetic arm was stopped by an environment restart after epoch 11 of 12; its best epoch so far
is used. Seed 1 finished.)

## What this means

* **Real faint defects are already caught.** WM-811K's faintest quarter of each defect class (lowest share of failing
  dies) is missed only 0.8% of the time by the shipped model. The large faint-defect misses (34% at 15-35% fill) appear
  only on generated wafers.
* **Faint synthetic data "fixes" the generated wafers by calling everything a defect.** At a threshold that keeps
  real misses at 1%, it flags every MixedWM38 good wafer and every generated good wafer. It also costs 2-5 points of
  real macro-F1 and adds 8 points of real false alarms. That is the rule's "synthetic hurts real", so it is not used.
* **Making real maps fainter** halves synthetic faint misses but costs 6 points of real macro-F1 and flags almost every
  MixedWM38 good wafer. Rejected.
* **Cleaned training labels alone** stay within the 10-seed spread of the shipped recipe (sd about 0.009), so there is
  no gain to ship. The cleaned labels do change how the shipped model *scores*: 12 of its 27 test misses were bad labels.

Since no model changed, the checker, NumPy twin, app and HF demo stay as they are.
