# Process sensor models (separate from the wafer-map classifier)

These two datasets hold process sensor readings, not wafer maps. They cannot be joined to
WM-811K or MixedWM38 (different fabs, no shared wafer or lot ids), so they get their own
pass/fail models here instead of feeding the map CNN.

| | SECOM | Wafer (Olszewski) |
|---|---|---|
| What a row is | one production unit, 590 anonymised sensor values | one wafer in a plasma etch chamber, 6 sensor time series |
| Size | 1,567 units, 104 fails (6.6%) | 1,194 wafers, 127 abnormal (10.6%), 104 runs |
| Label | in-house line test pass/fail | normal / abnormal etch |
| Grouping for the honest split | time (no lot ids): rolling-origin, train on earlier units | run (batch) |
| Licence | CC BY 4.0 ([UCI 179](https://archive.ics.uci.edu/dataset/179/secom), doi:10.24432/C54305) | none stated in the raw release (see below) |

## Results (out-of-fold, 95% bootstrap intervals in the JSON)

**SECOM** (`reports/process/secom/results.json`)

| Split | Model | ROC AUC | Balanced error | Fails caught at 5% false alarms |
|---|---|---|---|---|
| Time-ordered (honest) | logistic | 0.58 [0.51, 0.64] | 0.46 | 8% |
| Time-ordered (honest) | gradient boosting | 0.57 [0.51, 0.64] | 0.46 | 8% |
| Shuffled (LEAKED) | logistic | 0.68 | 0.37 | 21% |
| Shuffled (LEAKED) | gradient boosting | 0.74 [0.69, 0.78] | 0.35 | 18% |

The UCI page's baselines (balanced error 0.335 to 0.401) used shuffled 10-fold CV, so they
match the leaked row. Trained on earlier units and tested on later ones, the models are barely
better than chance: the fail rate swings from 22% (July) to 3% (September), and what separates
fails in a shuffled split does not carry forward in time. SECOM is useful for ranking sensors
and studying drift, not as a fail predictor. Why, in detail: [WHY_SECOM_FAILS.md](../reports/process/secom/WHY_SECOM_FAILS.md)
(`process/secom/drift.py`): the timestamp alone gets shuffled-CV AUC 0.67, the sensors drift so much
that the first and second halves of the period are told apart with AUC 0.999, and the sensors that
separate fails in one half are not the ones that do in the other.

**Wafer** (`reports/process/wafer/results.json`)

| Split | Model | ROC AUC | Balanced error | Normal wafers flagged to catch 90% of abnormal |
|---|---|---|---|---|
| Grouped by run (honest) | series length only | 0.85 | 0.20 | 41% |
| Grouped by run (honest) | logistic | 0.985 | 0.030 | 0.1% |
| Grouped by run (honest) | gradient boosting | 0.996 [0.99, 1.00] | 0.036 | 0.9% |
| Shuffled (LEAKED) | gradient boosting | 0.996 | 0.020 | 0% |

Grouping by run costs little here. At the threshold picked on training folds the grouped
gradient-boosting model catches 122 of 127 abnormal wafers and flags 35 of 1,067 normal ones.
Most abnormal wafers are deliberately odd test wafers ("Oxide dummy", "Nitride",
"Resist, no poly"), which are easy; the true process faults are few (missed or early endpoint:
6 of 7 caught; "Poly, no resist": 4 of 6).

## Running

```
python process/secom/datacard.py <dir with secom.data, secom_labels.data> reports/process/secom
python process/secom/train.py    <same dir> reports/process/secom
python process/wafer/datacard.py <dir holding normal/ and abnormal/> reports/process/wafer
python process/secom/drift.py    <secom dir> reports/process/secom
python process/wafer/train.py    <same dir> reports/process/wafer
python process/wafer/export_model.py <wafer dir> reports/process/wafer models/process   # demo model
python src/check_etch_twin.py    <wafer dir>                                            # NumPy twin check
```

The Wafer model is in the demo app as the **Etch sensors** page (`app/views/3_Etch_sensors.py`),
scored by NumPy only (`src/etch_np.py`, `models/process/etch_np.npz`). Its example wafers are
synthetic, drawn from group-average traces, because the raw data cannot be redistributed.

Each loader stops if the counts differ from the published ones.

## Data sources and licences

- **SECOM**: McCann, M. & Johnston, A. (2008). SECOM [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C54305. CC BY 4.0. UCI lists "591 attributes": the 590 columns of
  `secom.data` plus the label. Download from the UCI page; not stored in this repository.
- **Wafer**: Olszewski, R. T. (2001). *Generalized Feature Extraction for Structural Pattern
  Recognition in Time-Series Data.* PhD thesis, Carnegie Mellon University. The raw release
  (`wafer/normal`, `wafer/abnormal`, README naming the author) states no licence. CC BY 4.0
  applies only to the cut-down UCR univariate version (one series per wafer, no run ids,
  [Zenodo 11198387](https://zenodo.org/records/11198387)). The project owner chose on
  2026-12-18 to use the raw release for its run ids and six sensors. The raw files are **not**
  redistributed here; only derived metrics are.
