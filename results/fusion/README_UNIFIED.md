# Unified Multi-Modal Fusion — README (Task 4.6 deliverable)

## What this is
Output of `scripts/run_fusion.py`, which fuses:
- **Base module** (Vasanth/Intern 2) — EchoNet-Dynamic echo + ECG-embedding-metadata
  predictions, 1288 patients, `data/base_scores/*.json`.
- **Extended module** (Tushar) — biosensor + lipid clinical risk model, 1026
  held-out patients, Dempster-Shafer fused 3-class probabilities from
  `results/biosensor_lipid/v6/clinical_scoring_results_v6.parquet`.

> **Note on this directory vs. `results/fusion/`:** `scripts/run_fusion.py`
> writes its real output here, to `outputs/` (matching this task's original
> spec naming). `results/fusion/` is a committed snapshot copy of the same
> run, kept so this module follows the same `results/<module>/` layout as
> every other module in this repo. Re-run `scripts/run_fusion.py` and then
> copy `outputs/{unified_scores,models,plots,reports}` into `results/fusion/`
> to refresh both together — don't edit only one.


Strategies run: Early, Intermediate, Late (alpha sweep), Cross-Attention
(primary, outputs a 768-d unified latent), and an XGBoost meta-learner
stacking all 5 (5-fold CV). Winner is isotonic-calibrated; ECE/MCE and
reliability diagrams are produced before and after calibration.
`unified_score.json` is exported per patient in the official schema.

## ⚠️ Read this before trusting any number below
**Base and Extended are disjoint, unrelated patient populations.** EchoNet's
1288 patients and Tushar's biosensor cohort's 1026 patients are not the same
people and share no ground-truth pairing. `data_loader.validate_inputs()`
already documents this (`same_patient_ordering: "N/A — disjoint patient
populations"`). Every fusion strategy here is therefore a **simulated
pairing** (matched by array position / simulated Base-probs derived from
Tushar's own disease probability), not a real per-patient multimodal fusion.
This was already known/documented by the original authors of
`data_loader.py` before this audit — it is not something introduced here.

**Result of running it with real data:** no fusion strategy reaches
AUROC > 0.9 (best OOF AUROC ≈ 0.64, XGBoost meta-learner). This is the
expected, honest consequence of fusing two populations with no real shared
signal — it is not a tuning bug. Compare to Tushar's own validated
biosensor+lipid baseline alone, which reaches **AUROC 0.986** on its own
real, correctly-split, non-leaking data (`scripts/train_validated_baseline.py`).
**Do not quote the fusion numbers below as the project's headline result** —
quote the validated biosensor+lipid baseline for that, and present fusion as
an architecture demonstration pending real paired multimodal data.

## Known data-quality caveat in Base scores
`data/base_scores/*.json` max softmax value across sampled records caps at
**0.5757**, consistent with the previously-identified "double-softmax" bug
in the Base-model notebook (softmax applied twice, compressing confidence).
These are the pre-fix JSON outputs — fixing the notebook source does not
retroactively regenerate them. Base-module metrics here (AUROC 0.82,
balanced-acc 0.55) should be read with that caveat; they are not a clean
re-run of a corrected model.

## Comparison table (real data, this run)
| Model | BalAcc | Macro-F1 | AUROC | ECE | MCE |
|---|---|---|---|---|---|
| Base Module alone (Vasanth) | 0.547 | 0.563 | 0.818 | 0.264 | 0.350 |
| Extended Module alone (Tushar, fixed) | 0.541 | 0.539 | 0.559 | 0.095 | 0.361 |
| Early Fusion | 0.517 | 0.329 | 0.578 | 0.246 | 0.246 |
| Intermediate Fusion | 0.608 | 0.423 | 0.582 | 0.473 | 0.908 |
| Late Fusion (α=1.0) | 0.507 | 0.507 | 0.516 | 0.068 | 0.587 |
| Cross-Attention Fusion | 0.511 | 0.115 | 0.608 | 0.505 | 0.954 |
| XGBoost Meta-Learner (5-fold CV, OOF) | 0.522 | 0.519 | 0.635 | 0.059 | 0.441 |
| Intermediate Fusion + Isotonic Calibration | 0.500 | 0.473 | 0.568 | 0.102 | 0.326 |

Best raw strategy by balanced accuracy was Intermediate Fusion; isotonic
calibration reduced ECE/MCE but also dropped balanced accuracy by >3pp (a
known risk on a thin validation fold with 3 imbalanced classes), so the
export keeps **uncalibrated class predictions** with **calibrated
probabilities** for confidence reporting — this trade-off is logged in
`run_fusion.py`'s console output and reflected per-patient in
`unified_score.json`'s `calibration_params`.

## Deliverables produced by this run
- `outputs/unified_scores/*.json` × 1026 — official Task 4.6 schema
- `outputs/models/unified_fusion.pt` — Cross-Attention model state + config
- `outputs/models/xgboost_stacker.pkl` — meta-learner
- `outputs/reports/fusion_comparison_report.pdf`
- `outputs/plots/calibration_plots.png`, `calibration_plots_reliability.png`
- This file

## Reproducing
```
cp /tmp/g/INTERN-2/interim/base_scores/*.json data/base_scores/
cp results/biosensor_lipid/v6/{extended_embeddings.csv,features.parquet,clinical_scoring_results_v6.parquet,isotonic_calibration_frozen.pkl} data/extended/ or data/
cp results/biosensor_lipid/v6/extended_score_v6.json data/extended/predictions_v6.json
python scripts/run_fusion.py
```
