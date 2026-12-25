# Data Integrity Audit — Biosensor + Lipid Clinical Label

**Status: closed.** Finding: the reported AUC numbers on this dataset should
not be presented as validated clinical accuracy. Full evidence trail below,
written to stand on its own (resume bullet / conference abstract / viva
answer), with pointers into the deeper technical reports for anyone who
wants the raw numbers.

## One-sentence summary

The clinical label (`cardio`/`target`) in this dataset is plausibly a real
label from a public source, but every "lifestyle" feature this project's
explainability story relies on was fabricated after the fact from that same
label — proven with an exact, zero-overlap statistical split, not inferred.

## What was checked, and what was found

| # | Check | Method | Finding |
|---|---|---|---|
| 1 | Does the wearable-sensor data genuinely vary per patient? | Clustered biosensor columns (`hr_mean, hrv_sdnn, ppg_mean`, …) across all 6,837 rows | Only **53 unique real subjects**, each tiled across exactly 129 rows (53 × 129 = 6,837). Not per-patient signal. |
| 2 | Does a single feature alone predict the label near-perfectly? | Trained an independent FT-Transformer deep model with `heart_disease_risk_score` included | **Test AUC 1.0000.** A single threshold (`> 67.4`) on that one column alone gets 99.98% accuracy against the label. |
| 3 | Is the near-perfect signal isolated to that one column? | Retrained the same model with `heart_disease_risk_score` removed | **Test AUC still 0.994.** No other single remaining feature correlates with the label above r = 0.52 — the signal is spread across a *combination* of features, not one column. |
| 4 | What does the original raw data (before feature engineering) actually contain? | Directly compared the project's processed `features.parquet` against the original raw `fusion_dataset.csv` it was built from | The raw file has **only 19 real columns** (8 clinical + 11 biosensor) and **no "lifestyle" columns at all** — `daily_steps`, `diet_quality_score`, `stress_level`, `sleep_hours`, `alcohol_units_per_week`, `physical_activity_hours_per_week`, `fam_hist`, and `heart_disease_risk_score` were all added later, with no underlying measurement behind them. |
| 5 | Is `heart_disease_risk_score` independent of the label, or derived from it? | Grouped `heart_disease_risk_score` by label value | `target=0` group: max **67.4**. `target=1` group: min **67.4**. Zero overlap — a mathematical signature of a value computed *from* the label, not measured independently of it. |
| 6 | With every fabricated feature removed, what's left? | Retrained using ONLY the 19 real raw columns (8 clinical + 11 biosensor, no engineered additions) | Test AUC **0.984** — still well above published benchmarks (~0.78–0.80 AUC) for the public clinical dataset these columns resemble, pointing to synthetic/augmented data upstream of this repo as well, not just the obviously-fabricated columns. |

## Why this matters

A model can be architecturally correct, properly split (no train/test
patient overlap), properly calibrated, and still produce a number that
means nothing clinically — if the label or its inputs were constructed
rather than observed. That is the case here. No amount of re-architecting,
re-tuning, or ensembling fixes this; the fix is a label from a real,
independently diagnosed outcome, which this project does not have access to.

## What is still trustworthy

- The **pipeline engineering** — subject-grouped splitting (0 patient
  overlap verified in code), Elastic-Net + Dempster-Shafer fusion math, the
  45-test independent-recomputation validation suite, isotonic calibration
  — is real, correct, and demonstrated. This is the project's actual
  contribution.
- The **audit itself** — finding, proving, and tracing this issue to its
  root cause across two independent model architectures and the original
  raw source file — is a genuine, defensible piece of work in its own
  right.

## What is not trustworthy

- Any AUC/accuracy number from this dataset, presented as a working
  cardiovascular-risk predictor. Report it as "leakage-audited pipeline
  performance on a dataset with unresolved label circularity", not as
  validated clinical accuracy.

## Pointers to full detail

- `results/biosensor_lipid/leakage_audit/REPORT.md` — full numeric evidence
  for every row of the table above, plus the wearable-sensor leakage fix.
- `docs/STATUS.md` — where this fits into the project's overall deliverable
  status.
- `project_postmortem.md` — original architecture and pipeline description
  (the model design itself, independent of this label issue).
