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
`results/biosensor_lipid/leakage_audit/REPORT.md` has the full evidence.
Report these numbers as "leakage-audited pipeline performance", not as
validated clinical accuracy, until an independently diagnosed label is
available.

## VR — checked against INTERN_TASKS.pdf (Section 6, Prasanna Satla's spec) 2026-12-18

What the task doc actually asks for, vs. what `src/vr/` currently has:

| Required (Task 5.1–5.5) | Status |
|---|---|
| 5.1 Open3D prototype (standalone Python, heart + risk colour) | **Missing.** Never built; we went straight to A-Frame. |
| 5.2 A-Frame scene: 3D heart model | Done — `heart.glb`, plus score-driven cardiomegaly/fat-nodule/artery-narrowing cues. |
| 5.2 360° clinical-environment background | **Missing.** Have a stylised dark grid/holographic environment, not a 360° clinical photo/video background. |
| 5.2 Text panels for risk scores | Done — glass panels with gauge, donut, bar chart. |
| 5.2 WebXR controllers: navigation | Partial — `laser-controls`/cursor exist for a headset, untested on real hardware. |
| 5.2 WebXR controllers: patient-case selection | **Gap.** Patient dropdown is an HTML overlay — usable on desktop, but not reachable/usable inside an actual VR headset view. Needs an in-scene 3D menu for real WebXR use. |
| 5.2 Toggle different visualization modes | **Missing.** No mode toggle exists (only a performance quality toggle). |
| 5.3 Base / Extended / Unified scores shown together | **Partial, by necessity.** Only Extended (biosensor+lipid) is shown — Base (ECG+Echo) and Unified (fusion) have no trained model/output to show (no ECG training code exists anywhere; fusion code depends on Base, which doesn't exist). Shown honestly as "not available", not faked. |
| 5.4 Grad-CAM overlays, SHAP bar charts, attention graphs, feature tooltips | **Missing** from the VR scene itself (static PNGs exist in `results/`, not integrated into `src/vr/`). |
| 5.5 Patient dropdown/menu | Done (desktop). |
| 5.5 Recording/export of interactions | **Missing.** |
| 5.5 Cross-browser (Chrome/Edge/Firefox VR) | Untested beyond Chrome/Edge; Firefox and real headsets not checked. |
| 5.5 60+ FPS on VR hardware | Untested on real hardware; a quality toggle exists for weaker laptops. |
| Deliverables: `vr_prototype/` (Open3D) | Missing. |
| Deliverables: `aframe_scene/` | Present as `src/vr/` (different folder name, same content). |
| Deliverables: standalone non-VR dashboard | The same page works as one in a normal browser tab — not a separate build. |
| Deliverables: `integration_guide.md` | Missing. |
| Deliverables: `demo_video.mp4` | Missing. |
| Deliverables: `README_VR.md` | Present as `src/vr/README.md`. |

**Bottom line: the A-Frame scene is a real, working demo of the visualization idea, but it is not
the full Task 5.1–5.5 spec.** The biggest gaps for a winter-break finish, in priority order:
(1) an in-scene 3D patient-switch menu so it's actually usable in a headset, not just desktop;
(2) wiring the existing Grad-CAM/SHAP images from `results/` in as overlays/tooltips (reachable
with current assets, no new model needed); (3) Open3D prototype and demo video are quick but
currently undone; (4) Base/Unified score panels are blocked on ECG/Echo training code that no
one has supplied yet.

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
