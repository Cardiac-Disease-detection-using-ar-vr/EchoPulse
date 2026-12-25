# Changelog

Dated, human-readable summary of substantive changes. See `git log` for the
exact commit trail, and `docs/STATUS.md` for the full task-by-task audit.

## 2026-12-25 — VR: interaction recording/export (Task 5.5)

- Added a client-side-only interaction log to `src/vr/index.html`: records
  patient switches (`view_patient`, via `show()` so it covers the dropdown,
  in-headset menu buttons, and the `n`/prev-next keys alike), view-mode
  toggles, and quality toggles, each with a timestamp and elapsed session
  time.
- Added an "Export interaction log" button (and Ctrl+Shift+E) that downloads
  the full log as a JSON file. Nothing is sent anywhere; it's a local
  download only.
- Verified in headless Chromium with a stubbed A-Frame, since this sandbox
  blocks the cdnjs host the real library loads from: patient data loaded
  for real, all event types fired correctly and in order, and the
  downloaded file matched the in-memory log exactly. The shipped code is
  unmodified real A-Frame markup -- only the test harness used a stub.
  Recommend a quick real-browser smoke test, since the full visual scene
  wasn't exercised with the real library in this environment.
- This closes the last VR item that didn't need physical hardware; the two
  that remain (real-headset testing, Firefox cross-browser testing) do.

## 2026-12-25 — Data integrity audit: traced label circularity to root cause

- Independently re-confirmed the known label-circularity issue with a
  second, separate deep-learning architecture (FT-Transformer tabular
  model, trained from scratch): AUC 1.000 with `heart_disease_risk_score`
  included, 0.994 with it excluded (no other single feature correlates
  with the label above r=0.52).
- Traced the issue to its root cause by comparing the processed
  `features.parquet` directly against the original raw `fusion_dataset.csv`:
  `heart_disease_risk_score` and 6 other "lifestyle" columns do not exist
  in the raw source at all (fabricated during feature engineering);
  `heart_disease_risk_score` has an exact, zero-overlap split at 67.4
  between classes (proof, not inference, that it was computed from the
  label).
- Trained a clean baseline using only the 19 genuinely-real raw columns,
  no fabricated features: test AUC 0.984 — still above published
  benchmarks (~0.78-0.80) for the public dataset these columns resemble.
- Added `docs/DATA_INTEGRITY_AUDIT.md` (standalone writeup), updated
  `README.md`, `CONTRIBUTORS.md`, `docs/STATUS.md`,
  `results/biosensor_lipid/leakage_audit/REPORT.md`, and added a
  provenance banner to `project_postmortem.md` pointing to this audit.
- All experiment scripts/models for this investigation were kept outside
  the repo (scratch, not committed) — only the documentation changes above
  are tracked.

## 2026-12-23 — ECG: real R-peak detection + accuracy validation

- Added `src/ecg/detect_peaks_100.py`, extending the existing signal-cleaning
  chain (`preprocess_100.py`) from a 3-second demo slice to the full MIT-BIH
  record #100 (~30 min), then adding scipy-based R-peak detection
  (`find_peaks`) and per-beat HR/RMSSD/SDNN feature extraction.
- Validated detected peaks against record 100's real ground-truth beat
  annotations (±75ms tolerance): precision 0.9996, recall 0.9996,
  F1 0.9996 (2,272/2,273 true beats matched).
- Added `tests/test_ecg_rpeak_detection.py` (regression floor at 0.98) and
  `results/ecg/record_100_rpeak_detection.json`.
- Still missing for the ECG track: multi-record batch processing (only
  record 100 is present in this repo), label harmonization, and any trained
  classifier using these features — see `docs/STATUS.md`.

## 2026-12-21 — Repo-wide industry/conference polish

- Found and fixed a real bug in the fusion calibration export: isotonic
  lookup tables were being truncated to their first 5 points plus a literal
  `"..."` placeholder, which both broke JSON Schema validation and meant
  `unified_score.json` could not actually be used to reproduce calibrated
  probabilities. Fixed to export the full tables; regenerated all 1,026
  `unified_scores/*.json` and the fusion comparison report/plots/models.
- Added the previously-missing `schemas/unified_score.schema.json` and
  `schemas/base_score.schema.json`, with real (now schema-valid) examples.
- Added regression tests (`tests/test_fusion_calibration.py`,
  `tests/test_schemas.py`) so the truncation bug and schema drift can't
  silently reappear.
- Added `pyproject.toml` (packaging + pytest + ruff config), a `Makefile`
  for common commands, and a CI workflow (`.github/workflows/ci.yml`)
  running lint + tests on every push/PR.
- Cleaned remaining lint errors (`ruff check`) across `src/` and `scripts/`:
  removed dead variables, fixed multi-statement lines, reorganized a stray
  import — all in the actively-maintained pipeline code, not the verbatim-
  ported validation script (kept as-is for provenance).
- Ported in the real Intern 1 (ECG) source repo
  (`swastikaghosh19/Echopulse`) after it was found to exist — corrected
  earlier docs that said no ECG work had been done by anyone.
- Corrected attribution across README/CONTRIBUTORS/STATUS: Tushar was
  Intern 3 (Biosensor+Lipid), not a separate track; linked all 4 original
  upstream per-intern repositories.

## 2026-12-20 — VR fixes, heart pathology realism, client-side calculator

- Found and fixed a canvas-rendering bug: `context.scale(2,2)` was called on
  every redraw against the same persistent 2D canvas context, compounding
  the transform on every patient switch and eventually drawing panel
  content off-canvas (looked like panels randomly going blank).
- Added real per-patient Explainability-view content (local factors,
  clinical advice, safety tips) in place of a placeholder.
- Added mesh-level heart disease tinting/mottling that scales with risk
  score, beyond the existing size/nodule/ring overlay cues.
- Built and deployed `src/vr/predict.html`, a client-side risk calculator
  verified numerically identical (max diff 2×10⁻¹²) to the trained model
  across all 1,026 real test patients; added rule-based clinical safety
  flags, local-explanation factors, out-of-range warnings, a printable
  report, and assessment history.
- Deployed the VR scene to GitHub Pages via GitHub Actions
  (`.github/workflows/deploy-vr.yml`).

## 2026-12-18/19 — Fusion audit, Echo bug fix, VR build-out

- Found and fixed a schema-mismatch bug that meant the Fusion pipeline
  (Intern 4) never actually ran on real data.
- Found and fixed a double-softmax bug in the pre-computed Echo/Base model
  scores (confidence capped at 0.576 across all 1,288 patients).
- Completed the remaining VR deliverables (Open3D prototype, 360°
  background, in-headset patient menu, SHAP explainability panel, demo
  video, integration guide).

## 2026-06 — Original Biosensor + Lipid pipeline (summer build)

- Built the signal-processing, feature-engineering, TCN+FT-Transformer
  model, and Dempster-Shafer α₁/α₂/common_alpha scoring pipeline, validated
  by a 45-test suite. See `project_postmortem.md` for the full writeup.

## 2026-12 (date of discovery) — Winter re-audit of the summer pipeline

- Found and fixed subject-level wearable-sensor leakage (53 real subjects
  tiled across 6,837 rows; 95% of subjects spanned train/test in the
  original split).
- Investigated and confirmed — not swept under the rug — that the clinical
  label itself is likely circular/synthetic: single ordinary features
  separate it almost perfectly even after the leakage fix, and retraining
  on lifestyle-only features with a correct subject-grouped split still
  scores implausibly high (AUC 0.831). Documented in
  `results/biosensor_lipid/leakage_audit/REPORT.md`.
