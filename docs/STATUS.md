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

## Data validity — resolved (badly)

This was previously an open question ("why is AUC ~0.996 even after removing the
leaked feature?"). It is now answered, and the answer is not good news:

1. **Wearable-sensor leakage, confirmed and fixed.** Only 53 real BIDMC subjects
   exist in the biosensor data; they were tiled onto all 6837 clinical rows (53
   groups of 129 rows). 95% of those groups spanned train/val/test in the
   published v6 split. Fixed with a subject-grouped split
   (`scripts/audit_subject_leakage.py`).
2. **Label circularity, confirmed, not fixable here.** Even with (1) fixed and
   `heart_disease_risk_score` dropped, ordinary single features (systolic BP
   alone: AUC 0.96, cholesterol alone: 0.92, map/diastolic BP: 0.92–0.94) still
   separate the `cardio` target almost perfectly — not realistic for a real
   diagnosed-CVD outcome. The label looks like a near-deterministic formula over
   these same clinical features. This needs an independently diagnosed label to
   fix properly; it cannot be patched from the data we have.

Full numbers and methodology: `results/biosensor_lipid/leakage_audit/REPORT.md`.
**Report the pipeline (feature engineering, fusion, calibration, subject-aware
splitting) as the contribution — do not present the AUC number as real clinical
performance without this caveat.**
