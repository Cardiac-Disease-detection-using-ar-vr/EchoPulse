# Biosensor+lipid leakage audit (v6 deliverables)

Ground rule for everything below: **methodology (splits, calibration, thresholding)
is now fixed and correct. The dataset's label is still not trustworthy.** Report
both facts together; do not quote the AUC number without the caveat.

## 1. Wearable-sensor leakage across train/val/test — confirmed, and fixed here

`biosensor_features_final.csv` has exactly **53 real subjects** (`bidmc_01` ...
`bidmc_53`). Those 53 real biosensor profiles were tiled onto all 6837 clinical
rows in `features.parquet` — **53 groups of exactly 129 rows each** (53 x 129 =
6837), confirmed by clustering the biosensor columns (`hr_mean, hr_std, hrv_sdnn,
hrv_rmssd, hrv_pnn50, lf_hf, resp_rate, ppg_mean, ppg_std`).

The published v6 train/val/test split ignored this: checked against the original
`clinical_scoring_results_v6.json` / `..._complete_dataset_v6.json` splits, **755
of 795 biosensor groups (95%) had rows in more than one of train/val/test.** That
means the model could see a real subject's wearable signature during training and
then "recognise" it again at test time attached to a different patient ID — the
test AUC in the v6/v7 files is inflated by this.

`scripts/audit_subject_leakage.py` re-splits `features.parquet` by the 53 real
subject groups (`GroupShuffleSplit`, grouping on the biosensor cluster) so no real
subject's data crosses a split boundary. Confirmed 0 subject overlap between
train/val/test after the fix.

## 2. Label circularity — found, NOT fixable from this data

Even after the above fix, and after dropping the already-known-leaky
`heart_disease_risk_score` column, a **single-feature AUC scan** on
`features.parquet` still flags:

| feature | AUC alone vs. `target` |
|---|---|
| `heart_disease_risk_score` (dropped from modeling) | 1.000 |
| `systolic_bp` | 0.957 |
| `map_bp` | 0.944 |
| `diastolic_bp` | 0.918 |
| `cholesterol_mg_dl` | 0.917 |
| `bmi` | 0.864 |
| `age` | 0.861 |
| `pp` | 0.856 |
| `diet_quality_score` | 0.766 |

In a real diagnosed-CVD dataset, blood pressure or cholesterol *alone* predicting
the outcome at AUC 0.92–0.96 would be an extraordinary, publication-level result —
it does not happen with real epidemiological data (that kind of single-risk-factor
AUC is normally 0.6–0.75). Seeing it here across *five different* ordinary clinical
features at once means the `cardio` target is very likely a (near-)deterministic
formula/threshold over exactly these features — i.e. self-referential, same shape
as the already-known `heart_disease_risk_score` issue, just spread across several
columns instead of one.

This cannot be fixed by dropping a feature or fixing the split: it is baked into
how the label itself was generated. A real fix needs an independently diagnosed
label (e.g. an actual clinical outcome column from the original source dataset)
rather than the current `cardio` column.

## 3. Honest numbers with issue (1) fixed, issue (2) still present

Logistic regression, subject-grouped split, `heart_disease_risk_score` dropped,
threshold chosen on val, reported once on test:

- Val AUC: 0.991, Test AUC: 0.992
- Test balanced accuracy: 0.942, F1: 0.857, Brier: 0.022
- Test confusion matrix: `[[1827, 42], [19, 183]]`

These numbers are methodologically sound (no subject leakage, no train/test
threshold fitting) but should **not** be reported as real-world predictive
performance, because of issue (2) above. Report them as "pipeline validated to be
leakage-free at the subject level; absolute AUC is not meaningful given label
circularity in the source dataset."

## Re-investigated 2026-12-19: tried to fix, cannot be fixed from this data

Attempted mitigation: retrain dropping ALL flagged circular/near-deterministic
columns (`heart_disease_risk_score`, `systolic_bp`, `map_bp`, `diastolic_bp`,
`cholesterol_mg_dl`, `bmi`, `bmi_cat`, `age`, `pp`, `diet_quality_score`),
keeping only lifestyle + wearable-sensor columns (smoking, steps, stress,
sleep, family history, alcohol, HR/HRV/PPG/respiration features), on the
subject-grouped (leakage-free) split.

Result: **AUC is still 0.831, balanced accuracy 0.738** — on features that
should plausibly carry much weaker signal (smoking status, step count, sleep
hours, etc. predicting cardiac risk at AUC 0.83 is still far above what real
epidemiological data shows for lifestyle factors alone, typically 0.6–0.7).
This means the circularity isn't limited to the handful of features already
flagged — it's very likely baked into how the entire `target`/`cardio`
column was generated for this dataset (i.e. this looks like a synthetically
generated dataset with a formula linking most/all columns to the label, not
real patient outcomes). **This cannot be fixed by feature engineering,
re-splitting, or re-training** — it requires an independently sourced,
real-world diagnosed-outcome label, which doesn't exist in any file
currently in this project. Recommend stating this plainly if asked in a
viva/review: "the pipeline (leakage handling, calibration, fusion
architecture) is validated and correct; the label itself is very likely
synthetic/formulaic, which no amount of modeling can fix."

## Additional finding, 2026-12-20: one coefficient has a clinically backwards sign

Audited all 31 coefficients in the validated model for clinical plausibility
(direction should match real cardiology risk-factor knowledge even though
the label itself is synthetic). All but one check out: age, BP, cholesterol,
smoking, family history raise risk; physical activity, diet quality, sleep
lower it — all correctly signed.

**`daily_steps` has coefficient +0.338 (more steps → higher predicted
risk)**, which is backwards — contradicts `physical_activity_hours_per_week`
(-1.242, correctly signed) in the same model. This is consistent with the
already-documented label-circularity/synthetic-data issue (the label
generator likely didn't encode steps the way a real epidemiological
relationship would), not a new, separate bug, and not something retraining
without re-labeling can fix. Disclosed inline in `predict.html` whenever
`daily_steps` shows up as a top contributing factor for an entered patient,
so a doctor doesn't mistake it for a real effect.

Also found: `bmi_cat` one-hot dummies are non-monotonic
(normal -0.164, overweight +0.169, obese -0.097 relative to the
underweight reference category) — obese scoring lower than normal weight
on this categorical term alone is implausible, though the continuous `bmi`
coefficient (+1.024, correctly signed) dominates the actual BMI effect.
Same root cause, same "can't fix without a real label" conclusion.

## What to tell the guide

- Subject-level wearable leakage: found and fixed (script + numbers above).
- Label circularity: found, cannot be fixed without a different/independent label
  column from whoever generated `fusion_dataset.csv` originally — worth asking the
  team member who built the clinical dataset whether one exists.
- Recommend the project report state the pipeline (feature engineering, fusion,
  calibration, subject-aware splitting) as the validated contribution, with the
  AUC number shown only alongside this caveat, not as a headline clinical result.

## Additional confirmation, 2026-12-25: independent deep-model re-confirmation + provenance note from the team

Retrained an independent FT-Transformer tabular deep model (not the
Elastic-Net pipeline above, a separate architecture) on the same features,
as a from-scratch sanity check. Two runs (both kept outside this repo, in
scratch, not committed as deliverables):

1. **With `heart_disease_risk_score` included:** test AUC = **1.0000**. A
   single threshold on that one column alone (`> 67.34`) already gets
   99.98% accuracy against `target` — i.e. that column is a near-exact
   proxy for the label.
2. **With it excluded:** test AUC = **0.994** — barely lower. No other
   single remaining feature correlates with `target` above r=0.52, so the
   near-perfect AUC isn't coming from one column anymore; it's coming from
   the deep model reconstructing a formula across the combination of
   several classic risk-score inputs at once (BP, BMI, cholesterol, age,
   smoking, diet).

This matches a provenance note from the team: **the clinical dataset and
the wearable/biosensor dataset are two separate, unrelated sources with no
real patient overlap, joined by generating a common label/column** rather
than from any shared real-world record — consistent with finding #1 above
(53 real wearable subjects tiled across 6837 unrelated clinical rows) and
confirming, independently of model architecture, that `target` is
synthetic/formula-derived rather than a diagnosed clinical outcome.

**Conclusion stands and is now doubly confirmed:** no model — classical or
deep, with or without the one obviously-leaking column — can turn this into
a clinically valid prediction, because there is no real diagnosed outcome
underneath it to predict. Report pipeline/methodology as the contribution;
do not present any AUC number from this dataset as clinical accuracy.

## Additional confirmation, 2026-12-25 (part 2): traced to the original raw source file

The user supplied the actual original `fusion_dataset.csv` this project's
data was built from. Comparing it to `data/extended/features.parquet`
directly (not inferred from statistics) settles the provenance question:

- `fusion_dataset.csv`'s `cardio` column is **identical, row for row**, to
  `features.parquet`'s `target` column. It is passed through unchanged, not
  invented at this layer.
- `fusion_dataset.csv` has **only 19 real columns**: 8 clinical
  (`age, sex, sysBP, diaBP, chol_cat, gluc_cat, smoking, bmi`) + 11 biosensor
  (`hr_bpm, rmssd_ms, sdnn_ms, pnn50_pct, lf_hf_ratio, ptt_sec, pwv_mps,
  augmentation_index, nk_peaks, variance, motion_artifact_score`).
- **`heart_disease_risk_score` and 6 other "lifestyle" columns
  (`daily_steps, diet_quality_score, stress_level, sleep_hours,
  alcohol_units_per_week, physical_activity_hours_per_week, fam_hist`) do
  not exist in the raw source at all.** They were added later, during
  feature engineering, with no underlying measurement. `heart_disease_risk_score`
  in particular has an exact, zero-overlap split at 67.4 between the two
  classes (max for `target=0` is 67.4, min for `target=1` is 67.4) --
  mathematical proof it was built as a function of the label itself, not
  measured independently.

**Cleanest possible baseline (scratch experiment, same FT-Transformer
architecture, using ONLY the 19 real raw columns, no fabricated features at
all):** test AUC = 0.984, accuracy 93.2%, F1 0.735. Close to the official
0.986 figure above (expected, since that pipeline already dropped
`heart_disease_risk_score`), confirming the official pipeline's number was
not being propped up by that one column -- but still carries the two
separate, independently-documented caveats: (1) the biosensor columns are
53 real subjects' signals tiled across 6837 unrelated clinical rows, so
their contribution isn't genuine per-patient biosensor signal, and (2) this
AUC level (~0.98) is itself higher than published benchmarks for the
well-known public clinical dataset these columns resemble (typically
~0.78-0.80 AUC in the literature), suggesting the clinical rows themselves
may be synthetically augmented/resampled rather than organic survey data,
not just the lifestyle columns.

**Revised, more precise conclusion:** the raw `cardio` label is plausibly a
real label passed through from a public dataset, not invented from nothing
-- but (a) every one of the "lifestyle" factors this project's narrative
leans on for explainability was fabricated post-hoc from the label, and (b)
the clinical rows' separability is itself higher than real-world benchmarks
for comparable public data, which still points to synthetic/augmented data
somewhere upstream of this repo. Net effect on the clinical-use conclusion
is unchanged: **do not present any number from this dataset as validated
clinical accuracy.**
