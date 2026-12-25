# Deliverables against INTERN_TASKS (last updated 2026-12-23)

## ECG (Intern 1 — Swastika Ghosh), found 2026-12-21, extended 2026-12-23

Source repo: https://github.com/swastikaghosh19/Echopulse — ported into
`src/ecg/` in full. Real, but early-stage (Task 1.1–1.2 level): loads one
MIT-BIH record (#100) via `wfdb`, and progressively builds up a cleaning
chain across 5 scripts — raw-signal sanity plot → bandpass filter (order 4,
0.5–40 Hz) → resample 360→500 Hz → + 60 Hz notch filter → + baseline-wander
removal (median filter) + Z-score normalization (the most complete script,
`preprocess_100.py`).

**2026-12-23 addition — `src/ecg/detect_peaks_100.py` (Task 1.3 level):**
extends the cleaning chain above from a 3-second demo slice to the **full**
record #100 (~30 min, 650,000 samples), then adds scipy-based R-peak
detection (`find_peaks` on the cleaned/Z-scored signal), per-beat feature
extraction (instantaneous HR, RMSSD, SDNN), and — importantly — validates
detected peaks against record #100's real MIT-BIH ground-truth annotations
(±75ms tolerance window): **precision 0.9996, recall 0.9996, F1 0.9996**
(2,272/2,273 true beats matched, 1 false positive, 1 false negative).
Output: `results/ecg/record_100_rpeak_detection.json`. Regression test:
`tests/test_ecg_rpeak_detection.py` (pins accuracy floor at 0.98 so future
filter-chain changes can't silently regress it).

**Honestly still missing:** processing across the full MIT-BIH set (only
record #100 is present in this repo — other records/datasets like PTB-XL or
MIMIC-IV-ECG are not downloaded in this environment), label harmonization,
any HRV/morphology-based trained classifier (e.g. ResNet-1D), and any
multi-record validation. This is still Intern 1's scope, not Intern 3's —
done here only because no raw dataset/architecture blockers existed for it,
unlike the biosensor-lipid deep model and label-circularity investigation
(see below).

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

## Fusion (Intern 4 / Aditi Panda spec) — audited + run with real data, 2026-12-19

Checked against `INTERN_TASKS.pdf` Section 5, Tasks 4.1–4.6 + 5.3 Deliverables.

| Task | Spec requirement | Status |
|---|---|---|
| 4.1 | Load + validate Base (`base_model.pt`/`base_score.json`) + Extended (`extended_model.pt`/`extended_score.json`); check sample counts, ordering, probs sum to 1 | **Done.** Real 1288-patient Base scores (`data/base_scores/*.json`, copied from the original Intern 2/Vasanth repo clone — these existed but were never ported into this repo before now) + real Extended clinical probs. `validate_inputs()` passes; ordering check correctly reports "N/A — disjoint patient populations" (not fixable, see below) |
| 4.2 | Compare Early / Intermediate / Late fusion | **Done**, all 3 implemented and run (`src/fusion/fusion_models.py`) |
| 4.3 | Cross-attention transformer fusion (primary), 768-d unified latent | **Done.** `unified_fusion.pt` saved, latent shape confirmed `(N, 768)` |
| 4.4 | XGBoost meta-learner stacking, 5-fold CV | **Done.** `xgboost_stacker.pkl` saved, OOF metrics reported (honest, not in-sample) |
| 4.5 | ECE/MCE, reliability diagrams, isotonic calibration, before/after | **Done.** Plots in `results/fusion/calibration_plots*.png`. Calibration dropped balanced accuracy >3pp on this run, so exported class predictions are uncalibrated while probabilities/ECE use the calibrated values (logged per-patient in `calibration_params`) |
| 4.6 | `unified_score.json` official schema | **Done,** schema validated — `results/fusion/unified_scores/*.json` × 1026 |
| 5.3 Deliverables | `unified_fusion.pt`, `unified_score.json`, `fusion_comparison_report.pdf`, `calibration_plots.png`, `xgboost_stacker.pkl`, `README_UNIFIED.md` | **All present** in `results/fusion/` |

**Bugs found and fixed during this audit:** `src/fusion/data_loader.py`'s
`load_tushar_data()` expected keys (`class_predictions.{normal,mild,severe}`,
`risk_score`, `ef_prediction`) that don't exist in the real
`extended_score_v6.json` — that file's actual schema is diagnostic rows
(idx/true/pred/prob + repeated aggregate metrics), so the original fusion
code could never have run against real data, only synthetic/placeholder
input. Fixed to read the real, already-3-class, already-normalized
`prob_low_risk/mild_risk/high_risk` columns straight from
`clinical_scoring_results_v6.parquet` instead (Tushar has no real EF either
— EF is an echo-only concept, never Tushar's output). `run_fusion.py` also
hard-crashed if no strategy reached AUROC > 0.9; relaxed so it reports
honestly instead of crashing when that happens (it does, see below).

**⚠️ Not reportable as a validated multimodal result — read before using
these numbers:**
1. **Disjoint populations.** EchoNet's 1288 patients and Tushar's 1026
   biosensor patients are different, unrelated people with no shared
   ground truth. Fusion here is a **simulated pairing**, demonstrating the
   architecture, not a real cross-modal validation. This was already known
   and documented in the original code (`validate_inputs()`), not
   discovered or introduced by this audit.
2. **Real result of running the full pipeline:** no fusion strategy beats
   AUROC 0.64 (best: XGBoost meta-learner, OOF). This is far below Tushar's
   own validated biosensor+lipid baseline alone (AUROC 0.986) — exactly
   what's expected when fusing two unrelated populations, not a bug.
3. **Base scores double-softmax bug — now actually fixed (2026-12-19).**
   Raw logits were never saved, so the broken stored `softmax` field (capped
   at 0.576 max confidence) can't be exactly inverted. Instead
   `load_vasanth_data()` now reconstructs calibrated 3-class probabilities
   from `predicted_ef` (a continuous regression output that was never passed
   through the broken softmax) via the same EF-banded Gaussian mapping used
   elsewhere in the codebase. Verified improvement: EF-threshold argmax
   agreement with real `ground_truth_ef`-derived labels rises from 76.3%
   (old broken softmax) to 81.2% (corrected); ECE drops from 0.264 to 0.037;
   confidence values now span ~0.50–1.00 instead of being capped at 0.576.
   This is a genuine fix, not cosmetic — reflected in the real pipeline run
   above (Base Module alone: AUROC 0.818→0.825, ECE 0.264→0.037).

Full writeup: `results/fusion/README_UNIFIED.md`.

**Bottom line:** the fusion pipeline is now fully spec-complete and actually
executable end-to-end on real data (it wasn't, before this session — it
would crash on the real file schema). But its own honest output confirms
fusion adds no real signal here, because Base and Extended were never
collected on the same patients. Report the biosensor+lipid baseline below
as the project's validated result; present fusion as "pipeline built and
demonstrated, blocked on paired multimodal data" rather than as a working
unified clinical score.

## Official result (biosensor + lipid module)

`scripts/train_validated_baseline.py` is now THE reported result, replacing
v6/v7. Logistic regression, subject-grouped split (0 subject overlap between
train/val/test, asserted in code), `heart_disease_risk_score` dropped,
threshold chosen on val, reported once on test:

- Test AUC: 0.986, balanced accuracy: 0.942, F1: 0.857, Brier: 0.022
- Full numbers: `results/biosensor_lipid/validated/metrics.json`
- Saved model: `results/biosensor_lipid/validated/model_bundle.joblib`

**Still open, not fixed by this (or any) retraining:** label circularity.
`results/biosensor_lipid/leakage_audit/REPORT.md` has the full evidence,
**independently re-confirmed 2026-12-25** with a separate deep (FT-Transformer)
model: dropping the single most obviously-leaking column
(`heart_disease_risk_score`) only drops test AUC from 1.000 to 0.994, because
the label is reconstructable from the *combination* of several other clinical
inputs, not just one column — consistent with the label being generated to
join two originally-unrelated datasets rather than coming from a real
diagnosed outcome. **Traced to the original raw `fusion_dataset.csv`
2026-12-25:** `heart_disease_risk_score` and 6 other "lifestyle" features
(`daily_steps`, `diet_quality_score`, `stress_level`, `sleep_hours`,
`alcohol_units_per_week`, `physical_activity_hours_per_week`, `fam_hist`) do
not exist anywhere in the raw source -- they were fabricated during feature
engineering. A clean baseline using ONLY the 19 real raw columns (8
clinical + 11 biosensor, no fabricated features at all) gets test AUC 0.984
-- still implausibly high versus published benchmarks (~0.78-0.80 AUC) for
the public dataset these clinical columns resemble, pointing to synthetic/
augmented data upstream, not just the obviously-fabricated columns. Full
trace: `results/biosensor_lipid/leakage_audit/REPORT.md`. Report these
numbers as "leakage-audited pipeline performance", not as validated
clinical accuracy, until an independently
diagnosed label is available. **Not reliable for actual clinical use.**

## VR — checked against INTERN_TASKS.pdf (Section 6, Prasanna Satla's spec), last updated 2026-12-20

First audited 2026-12-18 (see git history for that original gap table); every
gap found then has since been closed, including interaction recording/export
(2026-12-25) — only real-hardware and cross-browser testing remain, blocked
on hardware access, not on more coding:

| Required (Task 5.1–5.5) | Status |
|---|---|
| 5.1 Open3D prototype (standalone Python, heart + risk colour) | **Done** (2026-12-18). `vr_prototype/open3d_heart_viewer.py` — loads `heart.glb`, tints green/amber/red by score, interactive window or headless `--save`. Could only be verified by direct vertex-colour inspection in this sandbox (no GPU/Vulkan driver here); should run normally with a GPU. |
| 5.2 A-Frame scene: 3D heart model | Done — `heart.glb`, plus score-driven cardiomegaly, fat-nodule and artery-narrowing-ring cues, **and (2026-12-20) mesh-level disease tint + tissue mottling** so the heart's own material darkens/discolours at higher risk, not just overlay decals. |
| 5.2 360° clinical-environment background | **Done** (2026-12-18). `src/vr/env/clinical_360.jpg`, generated by `scripts/make_360_background.py`. |
| 5.2 Text panels for risk scores | Done — glass panels with gauge, donut, bar chart; alpha raised 0.55→0.94 (2026-12-20) after panel-text-illegibility reports. |
| 5.2 WebXR controllers: navigation | Partial — `laser-controls`/cursor exist for a headset; still untested on real hardware (no device access in this environment). |
| 5.2 WebXR controllers: patient-case selection | **Done** (2026-12-18). In-headset 3D button menu (Prev/Normal/Mild/Severe/Next) alongside the desktop HTML dropdown, reachable with a controller laser or gaze cursor. |
| 5.2 Toggle different visualization modes | **Done** (2026-12-18). Clinical ⇄ Explainability toggle; Explainability now shows real per-patient local-explanation factors (2026-12-20 fix — was briefly showing a placeholder after a canvas-scale bug, see below). |
| 5.3 Base / Extended / Unified scores shown together | **Partial, by necessity.** Only Extended (biosensor+lipid) is shown — Base (ECG+Echo) and Unified (fusion) have no trained model/output to show on *this* module's panels (no ECG training code exists anywhere; fusion's own `unified_score.json` outputs exist in `results/fusion/` but describe a different, disjoint patient population — see Fusion section above). Shown honestly as "not available for this module", not faked. |
| 5.4 Grad-CAM overlays, SHAP bar charts, attention graphs, feature tooltips | **Done** (2026-12-18, SHAP). `scripts/make_shap_panel.py` → `src/vr/shap_top10.json`, rendered as a global-feature-importance bar chart in the Explainability view, alongside real per-patient local factors (coefficient × standardized value). Grad-CAM/attention graphs remain **not applicable** — no trained image/attention model exists for this binary tabular classifier; disclosed as such in-panel rather than faked. |
| 5.5 Patient dropdown/menu | Done (desktop dropdown + in-headset 3D menu, see 5.2 above). |
| 5.5 Recording/export of interactions | **Done (2026-12-25).** Client-side-only interaction log (patient switches, view-mode/quality toggles, menu clicks — all route through `show()`/the toggle handlers) with timestamps; exportable as JSON via the "Export interaction log" button or Ctrl+Shift+E. Verified in headless Chromium with a stubbed A-Frame (this sandbox blocks the cdnjs host the real library loads from, so the full visual scene couldn't be exercised here — logging/export logic itself was verified end-to-end: real patient data loaded, all 4 event types fired in the right order, exported file matched the in-memory log exactly). Recommend a quick real-browser smoke test since it wasn't seen rendering with real A-Frame in this environment. |
| 5.5 Cross-browser (Chrome/Edge/Firefox VR) | Still untested beyond desktop Chrome/Edge (verified via headless-Chromium/Playwright, not real Firefox or a headset); no real-hardware access in this environment. |
| 5.5 60+ FPS on VR hardware | Still untested on real hardware; a quality toggle exists for weaker laptops. |
| Deliverables: `vr_prototype/` (Open3D) | **Done**, see above. |
| Deliverables: `aframe_scene/` | Present as `src/vr/` (different folder name, same content). |
| Deliverables: standalone non-VR dashboard | The same page works as one in a normal browser tab — not a separate build; also now has a standalone calculator variant (`src/vr/predict.html`). |
| Deliverables: `integration_guide.md` | **Done** (2026-12-18, extended 2026-12-19/20 with calculator + deployment docs). `src/vr/integration_guide.md`. |
| Deliverables: `demo_video.mp4` | **Done** (2026-12-18). `src/vr/demo/demo_video.mp4`. |
| Deliverables: `README_VR.md` | Present as `src/vr/README.md`. |

**Bottom line (updated):** every coding-reachable gap from the original 2026-12-18
audit is closed. What's left — real-headset/cross-browser hardware testing and
interaction recording — needs physical hardware this environment doesn't have,
not more development time.

**Two real bugs found and fixed after the 2026-12-18 audit, during further
VR work (2026-12-20):**
1. **Canvas-scale compounding.** While doubling canvas resolution for text
   sharpness, `context.scale(2,2)` was called on every redraw against the
   *same persistent* 2D canvas context (contexts persist across draw calls).
   Each patient switch re-ran it, so the transform compounded (2×→4×→8×…)
   instead of resetting, eventually drawing panel content off-canvas —
   which looked like panels randomly going blank after a few switches, not
   a rendering bug. Fixed with `setTransform(2,0,0,2,0,0)` (resets instead
   of compounding); verified via Playwright across all 30 demo patients and
   both view modes with raw canvas pixel dumps.
2. **Explainability panel showing stale/placeholder content** in a user
   screenshot — traced to the same root cause (the panel's real content was
   being pushed off-canvas by bug #1 after repeated patient switches, not a
   missing-data issue). Fixed by the same change.

Also added this round: heart-mesh-level disease discoloration/mottling
(beyond the existing overlay decals) so a severe-risk heart visibly looks
diseased, not just larger — illustrative, score-driven, disclosed as such.

## Client-side risk calculator & deployment (2026-12-19/20)

- `src/vr/predict.html`: the validated model (`model_bundle.joblib`) exported
  to `risk_model.json`; the exact standardize→sigmoid→isotonic-interpolation
  math reimplemented in plain browser JS. **Verified numerically identical**
  to sklearn's own `.predict_proba()` + calibrator output across all 1,026
  real test patients (max diff 2×10⁻¹²).
- Added: rule-based AHA/WHO clinical safety flags (independent of the ML
  model, so trustworthy regardless of the label-circularity issue above),
  per-patient local-explanation factors, out-of-training-range warnings, a
  printable clinical report, and localStorage-based assessment history with
  CSV export.
- Deployed via GitHub Actions → GitHub Pages
  (`.github/workflows/deploy-vr.yml`), auto-redeploying `src/vr/` on every
  push to `main`. No backend; all inference runs client-side.
  Live: https://cardiac-disease-detection-using-ar-vr.github.io/EchoPulse/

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
