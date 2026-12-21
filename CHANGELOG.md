# Changelog

Dated, human-readable summary of substantive changes. See `git log` for the
exact commit trail, and `docs/STATUS.md` for the full task-by-task audit.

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
