# Wafer triage: wafer maps and process sensors

[![The live demo after scoring 200 wafers: the defects come first, each with its pattern named](demo/screenshot.png)](https://huggingface.co/spaces/fjkelly12/wafer-triage)

Automatic calls on three kinds of public semiconductor data, each tested on held-out groups (lots, runs or later time):

| Data | What it is | Model | Honest test | Result |
|---|---|---|---|---|
| **Wafer maps**: WM-811K (+ MixedWM38) | 811,457 test maps, 172,950 labelled in 9 classes; 38k mixed-defect maps | CNN + two shape checks + multi-label type CNN | 1,616 held-out lots | 1.15% of defects missed, 2.5% of good wafers flagged, no reviewer |
| **Etch sensors**: Olszewski "Wafer" (CMU 2001) | 1,194 wafers, 6 plasma-etch sensor traces each | gradient boosting on resampled traces | whole production runs held out | ROC AUC 0.996; 122/127 abnormal caught, 35/1,067 normal flagged |
| **Line sensors**: SECOM (UCI) | 1,567 units, 590 anonymised sensors, pass/fail | logistic, gradient boosting | train on earlier units, test on later | ROC AUC 0.58: **does not work**, see [why](reports/process/secom/WHY_SECOM_FAILS.md) |

The map tool is the main product; the etch model is a separate page in the demo; SECOM is kept as a write-up on
drift and leakage. Licences and sources: `SOURCE.md` (WM-811K: Kaggle copy, "CC0: Public Domain" as labelled by
the uploader; accepted by the project owner) and `process/README.md` (SECOM CC BY 4.0; the raw etch data states no
licence and is not redistributed).

**▶ Try it:** [live triage demo](https://huggingface.co/spaces/fjkelly12/wafer-triage) (runs in your browser; click "Use the demo batch", first load takes 20 to 40 s). Pages: map triage, Try your own maps, Reviewer workspace, Trends, **Etch sensors**, **Process causes**.

**🎬 Watch it:** a half-minute cut plays below; click it for the full [95-second walk-through](demo/wafer_triage_demo.mp4). `demo/record_demo.py` records both by itself.

[![Short walk-through: a batch of 200 wafers is scored, a flagged wafer is reviewed, a trend alert fires and a suspect tool is named](demo/preview.gif)](demo/wafer_triage_demo.mp4)

**📄 Start here: [SUMMARY.pdf](reports/SUMMARY.pdf)** (headline numbers with their spread over 10 training seeds, no-reviewer mode, multi-label calls, fab integration and trends, the new row-stripe pattern, calibration, the synthetic stress test, and the two sensor datasets).

**Map headline:** on 1,616 held-out production lots, with no human reviewer, the tool misses 1.15% of real defects (44 of 3,829) and flags 2.5% of good wafers (560 of 22,106); the `strict` setting misses 0.63% and flags 4.1%; with a reviewer, 89% of maps are sorted automatically at 99% accuracy. Before the second check (`src/fit_second_check.py`) it was 0.78% missed and 5.6% flagged; the 10-seed spread and `reports/SUMMARY.pdf` describe that earlier version. Over 10 training seeds: macro-F1 0.820 ± 0.009, misses 0.75% ± 0.10%, good wafers flagged 5.5% ± 0.4%.

## Layout

| Path | What |
|---|---|
| `prep/` | Runs where `LSWMD.pkl` lives. `convert_lswmd.py` streams the pickle with an allow-listed unpickler into a memory-mapped `maps.bin` and never builds a DataFrame. `datacard.py` writes the data card. `resize_all.py` makes 32×32 copies of all maps. |
| `splits/grouped_by_lot/` | Train/validation/test, grouped by lot (no lot in two splits). **The evaluation split.** |
| `splits/LEAKED_random_rows/` | Row-level random split, kept only to measure leakage. Never report from it. |
| `src/` | Data access (`wt_data.py`), model (`wt_model.py`), training, evaluation, attribution, unknown-pattern search, routing (`wt_infer.py`). |
| `app/streamlit_app.py` | The triage tool: page menu. The pages are `app/home.py` and `app/views/`; `app/ui.py` and `.streamlit/config.toml` hold the shared look. |
| `models/final/` | Shipped CNN (seed 1 of 10, picked on validation lots), temperature, thresholds and first check (`calibration.json`, `checker.pkl`), second check and its four detectors (`checker2.pkl`, `detector_*.pt`), multi-label CNN, sensitivity levels, novelty-gate reference, labelled grid sizes, NumPy copies. |
| `models/supervised_s*/` | Training logs of the 10 seeds (weights kept only for the shipped seed). |
| `docs/` | `INTEGRATION.md` (setup guide for a fab), example per-product settings. |
| `demo/` | Automatic demo recorder, and the video, preview and screenshot it makes. |
| `process/` | Separate pass/fail models on process sensor data (SECOM, Olszewski etch Wafer), with data cards, honest vs leaked splits, the SECOM drift study (`secom/drift.py`) and the etch-model export for the demo (`wafer/export_model.py`). Not wafer maps; see `process/README.md`. |
| `models/process/` | Shipped etch-sensor model as NumPy arrays (`etch_np.npz`, scored by `src/etch_np.py`, checked by `src/check_etch_twin.py`), its threshold and metrics, and synthetic example wafers. |
| `app/views/3_Etch_sensors.py` | Demo page: score one wafer's six etch-sensor traces (synthetic examples or your own files). |
| `tests/` | Tests: synthetic STDF files to a trend alert, per-product settings, broken and unusual files, every page of the app, the pilot report and what it must not contain. GitHub runs them on every pull request and before every deploy. |
| `reports/` | Every number and figure in the summary. `phase1/` holds the data card and the baselines. |

## Reproduce (CPU only)

```bash
pip install -r requirements.txt
# 1. data (on the machine with LSWMD.pkl; see prep/ docstrings)
python -I prep/convert_lswmd.py LSWMD.pkl data/          # ~20 s
python -I prep/datacard.py data/ reports/phase1/
python -I prep/resize_all.py data/ data/maps32 0 811457  # then concatenate chunks -> data/maps32.npy
# all_meta.npz and labeled_index.npz: lot ids tokenised (sha1 prefix), labels, die counts
# 2. models (about 10 min each on 4 cores)
cd src
python train_classifier.py --out ../models/supervised_s0
python pretrain_masked.py  --out ../models/pretext_s0
python train_classifier.py --out ../models/semisup_s0 --init ../models/pretext_s0/pretext.pt
python evaluate.py ../reports/eval supervised=../models/supervised_s0/model.pt semisup=../models/semisup_s0/model.pt
cp ../models/supervised_s0/model.pt ../models/final/
python calibrate_final.py supervised ../models/final/model.pt ../reports/eval ../models/final/calibration.json ../reports/calibration.png
python build_novelty_gate.py ../models/final/model.pt ../models/final/novelty_ref.npz ../reports/novelty_gate.json
python attribution.py ../models/final/model.pt ../reports/eval/test_outputs_supervised.npz ../reports/attribution
python ablation.py ../models/final/model.pt ../reports/attribution/ablation.json
python novel_patterns.py ../models/final/model.pt ../reports/novel
python evaluate_routing.py ../reports/routing_test.json
OMP_NUM_THREADS=1 taskset -c 0 python throughput.py ../data/throughput_maps.npz ../models/final ../reports/throughput.json
# 3. ten seeds, keep the best on validation, rebuild everything that depends on it
for s in 1 2 3 4 5 6 7 8 9; do python train_classifier.py --out ../models/supervised_s$s --seed $s; done
python seed_study.py 0 1 2 3 4 5 6 7 8 9           # -> reports/seed_study.json (spread, best seed by validation)
python edge_loc_fix.py ../models/final/model.pt    # checker variants for the Edge-Loc misses -> reports/edge_loc_fix.json
python adopt_best.py ../models/supervised_s1/model.pt   # calibration, novelty gate, both checks, sensitivity, NumPy copy, reports
python fit_second_check.py                        # second check alone, after train_detectors.py --fold 0..3 -> reports/second_check.json
python eval_multilabel_ensemble.py               # type-model weight (needs data/synth from build_synth.py); recorded in calibration.json "multilabel.ensemble"
python export_numpy.py ../models/final && python check_numpy_twin.py
python summary_figures.py && python make_summary.py
```

## Run the app

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

`app/requirements.txt` is a slimmer, CPU-only set for server hosting. Without PyTorch installed, the app falls back to `src/wt_infer_np.py`, a NumPy copy of the same model (`src/export_numpy.py` writes its weights; `src/check_numpy_twin.py` checks it matches). The no-reviewer checker runs there too, from `models/final/checker_np.npz` and `checker2_np.npz` (`src/export_checker_numpy.py`) with scipy-free shape features in `src/wt_shape_np.py`, and so does the multi-label model that names every defect type on a wafer (`multilabel_np.npz`). The hosted demo uses that copy to run in the browser, including the Reviewer workspace page (there, corrections are kept only as a CSV download).

The public repo's `similar_bank.npz` and `app/demo_review.npz` hold WM-811K maps only. `src/build_review_assets.py` also adds MixedWM38 maps; those are left out here because the re-upload we used is labelled CC BY 4.0 by its uploader while the original publisher only says "Data files © Original Authors", so redistributing the maps is not clearly allowed.

Upload a `.npz` with one 2-D array per wafer map (0 = off-wafer, 1 = good die, 2 = failing die; any size).
It is read with `allow_pickle=False`. A 200-map demo batch from held-out test lots is built in.

Routing, in order:
1. no failing dies → auto, "clean";
2. period-4 row stripes (2 rows fail, 2 pass; seen on the 40×40 product, never labelled) → human;
3. grid size never seen in labels → human;
4. unlike every labelled map (novelty gate) → human;
5. calibrated confidence below the threshold → human;
6. otherwise → auto.

The app opens in **no-reviewer mode** (toggle at the top): every map gets an automatic label, a map is called a
defect when P(any defect) clears the threshold in the `no_review` block of `models/final/calibration.json`
(set on validation lots for about a 1% defect-miss rate), and the rules above label maps instead of sending them
to a human ("Row-stripe", "Unknown product", "unverified").

## Use it in a fab

**One command for a pilot:** `python src/pilot_report.py FOLDER` scores a folder of your own wafer files on your own
computer and writes a short report of counts, plus the cases where your engineers disagreed with the tool. The report
holds no wafer maps and no real lot, product or tester names, and nothing is sent
([how it works](docs/INTEGRATION.md#pilot-report-one-command)).

`src/triage_service.py` scores STDF, SEMI E142 XML, CSV or `.npz` files from the command line, `src/api.py` serves
the same as a web API, and `src/drop_folder.py` watches a shared folder; all three write every wafer to a history
database that drives the trend alerts. `docker compose up -d` runs the API and drop folder on CPU, on-prem.
Per-product good bins, bin names, sensitivity levels and alert settings go in a JSON file (`WT_PRODUCT_CONFIG`).
The app has more pages: **Reviewer workspace** (keyboard review queue, bin view, corrections log),
**Trends** (alerts per product and tester). **Process causes** suggests which process steps to check for each
defect shape and, given the lots' route history from the MES, which tool or chamber the affected wafers share
(the demo uses simulated routes, since no public dataset has them). Setup guide: [docs/INTEGRATION.md](docs/INTEGRATION.md).
Tests: `pip install -r tests/requirements.txt`, then `python -m pytest tests -q` (no dataset or PyTorch needed).

## Caveats (details in the summary)

- All data is public and historical (WM-811K: one fab, pass/fail only; MixedWM38: partly simulated, no lots). A shadow-mode pilot on a fab's current STDF data is the only way to show the numbers hold in production.
- The 10-seed study covers the defect CNN. The multi-label CNNs (about 80 minutes per run on 4 CPU cores) have one seed each. Two are averaged to name defect types (`multilabel.pt` and `multilabel_synth.pt`, weight 0.85 on the second), each scored on the map's four quarter turns: synthetic mixed wafers named exactly went from 10% to 48% (31% before the turns were added), MixedWM38 exact set 94.9% to 95.5%, WM-811K unchanged or better ([details](reports/synth/RESULTS.md)); the synthetic test shares a generator with the second model's training data, so real fab mixed-defect wafers are needed to confirm it.
- The Edge-Loc fix is measured on MixedWM38's own test split, which comes from the same partly simulated source and holds only 57 normal wafers.
- The labelled set holds almost no clean wafers, and none from 7+ products that appear unlabelled. The routing rules cover both, and the model alone does not.
- Attribution, unknown-pattern clustering and the semi-supervised test were run on the seed-0 model.

## Licence

The code is released under the MIT licence (`LICENSE`). The datasets keep their own terms (see `SOURCE.md` and `process/README.md`); the MIT licence does not cover them.
