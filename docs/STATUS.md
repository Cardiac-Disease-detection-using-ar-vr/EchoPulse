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
