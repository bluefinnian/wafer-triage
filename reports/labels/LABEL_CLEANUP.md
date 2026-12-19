# Label clean-up pass v1 (2026-12-19)

The original labels are not edited anywhere. The cleaned labels sit next to them as a versioned file:

| Dataset | File | What it holds |
|---|---|---|
| WM-811K | `labels/wm811k_labels_clean_v1.csv` (read with `src/clean_labels.py`) | only the maps that were looked at: `keep`, `relabel` (with the new label) or `exclude` |
| MixedWM38 | project-internal only (per-map MixedWM38 labels are not published here) | no label changed; summary in `label_audit_mwm.json` |

## How maps were picked and decided

1. **Second opinion from a model that never saw the map's lot.** All 172,950 labelled WM-811K maps were split into 5 folds
   by lot, and each fold was scored by the shipped CNN recipe trained on the other four (`src/label_audit_oof.py`).
   Its overall agreement with the labels (macro-F1 0.827) matches the shipped model, so it is a fair second opinion.
   MixedWM38 was done the same way with an 8-output version, folds grouped by near-duplicate groups
   (`src/label_audit_oof_mwm.py`).
2. **Flagging.** Confident learning (Northcutt et al. 2021): a map is flagged when its own label's probability is under
   that class's typical level and another class is confidently likely (`src/label_audit_lib.py`). MixedWM38: any type
   whose probability contradicts the given 0/1 by more than 0.9.
3. **Blind look by eye.** Every flag where the model's suggested class had probability 0.8 or more was drawn at 52x52
   with only its given label (not the model's suggestion) and called "label right", "another class", or "no clear call"
   (`src/label_review_sheets.py`, calls in `visual_review_wm.json` / `visual_review_mwm.json`). The reviewer is
   Claude (an AI assistant), not a fab engineer.
4. **Rule (fixed before counting):** change a label only when the model and the look by eye name the same class. If the look
   by eye gives no clear call or a third class, exclude the map. If it confirms the given label, keep it. Flags the model
   was less sure of keep their label. Identical maps carrying different labels are excluded.

Why not let the model relabel on its own: on a sample of flags the model's suggestion was right only about half the
time, and many "defect -> none" suggestions were in fact faint scratches or small centre clusters, the very defects
the next step tries to catch.

## WM-811K results

| | Maps |
|---|---:|
| flagged | 1,530 (0.9%) |
| reviewed by eye | 922 |
| relabelled | 107 (train 65, validation 10, test 32) |
| excluded | 631 (train 469, validation 77, test 85), incl. 28 from identical-map label conflicts |
| kept | the remaining 172,212 |

Most common changes: none -> Random 45, Loc -> Edge-Loc 24, none -> Center 6, Edge-Loc -> none 6, Loc -> none 6.

## How much of the remaining error came from bad labels (shipped CNN, test lots)

| | Original labels | Cleaned labels |
|---|---:|---:|
| wrong calls | 981 | 868 (32 were relabelled maps the model had right, 81 sat on excluded maps) |
| macro-F1 | 0.826 | 0.836 with relabels only; 0.845 if excluded maps are also left out |
| missed defects, no-reviewer CNN threshold | 27 (0.71%) | 15 (0.39%) |
| good wafers flagged at that threshold | 24.5% | 24.2% |

So about 12% of the test errors and 12 of the 27 missed defects came from labels, not the model. The 0.845 is
optimistic: the excluded maps were chosen partly because a model disagreed with them, so leaving them out favours
models. The 0.836 (relabels only) is the fairer number.

## MixedWM38 results

400 of 37,910 maps flagged (the out-of-fold model got the exact type set right on 96.1%). All 400 were looked at:
the 58 flagged "Normal" maps really are clean (the model was wrong), and on the other 342 the disputed component
(mostly a Loc under heavy background noise) could neither be confirmed nor ruled out by eye. MixedWM38 maps were
generated with known components, so those keep their labels, marked unverified. No exact or near-duplicate groups
carry different labels. **No MixedWM38 label was changed.**
