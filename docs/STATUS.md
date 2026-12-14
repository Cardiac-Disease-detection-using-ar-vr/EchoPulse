# Deliverables against INTERN_TASKS (as of 2026-12-13)

## Biosensor + lipid

**v7 (current):** `results/biosensor_lipid/v7/`. Test AUC 0.982, recall 0.76 (the v7 figure marks the >80% recall target as failed).
The DS fusion step does not improve on `alpha1` alone (0.983 vs 0.982).
Calibration was fitted by cross-validation over all patients, test included; whether the coefficients were fitted on train only is unverified.

| Deliverable | State |
|---|---|
| Test metrics without the leaked feature | done: `results/biosensor_lipid/baseline/metrics.json` (tabular baseline, not TCN + FT-Transformer) |
| extended_score.json | partial: binary risk only; no mild class, EF or attention weights |
| shap_summary.png | done for the XGBoost baseline |
| Partial dependence plots, README_EXTENDED.md | not done |
| extended_model.pt retrained | not done: training code missing |

## Fusion

Code, report and plots exist, but use the old leaked predictions and simulated pairing. Not reportable.

## VR

Basic A-Frame scene in `src/vr/` (heart colour, score panel, patient switching). No Open3D prototype, charts, deployment or demo video; headset untested.

## Open question on the data

The baseline still reaches test AUC about 0.996 after removing `heart_disease_risk_score`.
That is unusually high for cardiovascular risk. Confirm how `fusion_dataset.csv` and its
`cardio` label were built, and whether any of it is synthetic, before reporting these numbers.
