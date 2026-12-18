# Why the SECOM model fails when tested the way it would be used

SECOM (UCI 179, CC BY 4.0) is 1,567 production units from one fab line, 19 July to 17 October 2008,
each with 590 anonymised sensor readings and an in-house pass/fail test (104 fails, 6.6%).
It is the best-known public semiconductor process dataset, and published results look decent:
the UCI baselines reach a balanced error of 0.335, and our own gradient-boosting model reaches
ROC AUC 0.74 with shuffled 5-fold cross-validation.

Trained on earlier units and scored on later ones, which is the only way a fab could use it, the
same model gets **ROC AUC 0.57 to 0.58**, barely better than a coin. This page explains the gap.
Numbers come from `process/secom/train.py` (`results.json`) and `process/secom/drift.py`
(`drift.json`, `drift.png`), and are reproducible from the UCI files.

![Fail rate by week, sensor effects in each half, AUC as training moves away from the test units](drift.png)

## What we found

1. **The date alone gets most of the way.** A model given only each unit's timestamp, scored
   with shuffled cross-validation, reaches ROC AUC **0.67** [0.61, 0.73]. With all 590 sensors it
   reaches 0.74. Most of what a shuffled split "learns" is *when* a unit was made, because fails
   come in bursts. With a proper time split the date is useless (0.56), as it should be.

2. **Fails come in bursts.** After a failing unit, the next unit fails 17% of the time; after a
   passing unit, 6%. Shuffling the order never gets above 11% (95th percentile of 1,000 shuffles).
   92% of fails have another fail within 24 hours. The weekly fail rate falls from 21% in late July
   to 1 to 3% in some September and October weeks.

3. **The sensors themselves drift.** A classifier can tell units from the first half of the period
   from units in the second half with ROC AUC **0.999**. 50 of the 446 usable sensors move by more
   than half a standard deviation between halves, and 32 sensors change their share of missing
   values by more than 20 points. Whatever the line changed between August and October (recipes,
   tools, maintenance; the data doesn't say), the inputs record it.

4. **The sensors that separate fails from passes change.** For each sensor we measured how
   differently fails and passes read, separately in each half. The two halves agree with a
   correlation of only **0.10**; the top-20 sensors of the first half and of the second half share
   **1** sensor, and 9 of the first half's top 20 point the other way in the second half. The top-20
   logistic sensors of consecutive time folds share 3 to 12 of 20.

5. **Accuracy drops as soon as neighbours in time leave the training set.** Cross-validating on 20
   contiguous blocks of about 4.5 days (future units still allowed in training) gives AUC 0.69;
   also dropping training units within 24 hours of the test block gives 0.64; within 72 hours,
   0.62. Training only on the past gives 0.58. Shuffled CV scores units using their neighbours from
   the same few hours, which share the same burst of fails and the same sensor state.

## What this means

- SECOM's published accuracy is largely leakage across time. A fab deploying a model trained this
  way would have seen close to chance performance on the next month's units.
- This is not a modelling failure we can tune away: with 104 fails, a fail rate that moves by a
  factor of 10 between weeks, and sensors whose meaning for pass/fail changes from one half of the
  period to the next, there is no stable pattern for any model to find in three months of data.
- What SECOM is good for: a teaching case for leakage and drift, and for monitoring. The drift
  checks above (adversarial validation, effect-size stability, missing-value shifts) are what a
  fab should run before trusting any sensor model, and they are cheap.
- That is why the demo has no SECOM page. The Wafer etch-sensor model, which holds up when whole
  production runs are held out (ROC AUC 0.996), is the sensor model in the demo.

## Caveats

- Sensors are anonymised and the source does not say what a unit is (wafer or lot), so we can
  show *that* the line changed, not *what* changed.
- Three months is short. A longer record might show a stable relationship that recurs.
- Results are for the two model families we tried (L2 logistic regression, gradient boosting,
  features dropped if over 50% missing, median imputation). The time-only and drift checks do not
  depend on the model.

Source: McCann, M. & Johnston, A. (2008). SECOM [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C54305 (CC BY 4.0). The data is not stored in this repository.
