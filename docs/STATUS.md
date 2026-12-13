# Deliverables against INTERN_TASKS (as of 2026-12-13)

## Biosensor + lipid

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

Nothing yet: no Open3D prototype, A-Frame scene, dashboard or demo video.

## Open question on the data

The baseline still reaches test AUC about 0.996 after removing `heart_disease_risk_score`.
That is unusually high for cardiovascular risk. Confirm how `fusion_dataset.csv` and its
`cardio` label were built, and whether any of it is synthetic, before reporting these numbers.
