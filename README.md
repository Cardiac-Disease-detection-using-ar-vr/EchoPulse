# EchoPulse — Cardiac Risk Prediction + VR Visualization

Multi-modal cardiovascular risk scoring, fused with Dempster-Shafer evidence
theory, delivered through a deployed WebXR scene where a clinician or patient
can enter their own values and see the prediction visualized on a 3D heart.

**Live demo:** https://cardiac-disease-detection-using-ar-vr.github.io/EchoPulse/

> Originally scoped across 5 parallel internship tracks (ECG, Echo, Biosensor+Lipid,
> Fusion, VR), each built in its own repository —
> [`Echopulse`](https://github.com/swastikaghosh19/Echopulse) (ECG),
> [`INTERN-2`](https://github.com/Cardiac-Disease-detection-using-ar-vr/INTERN-2) (Echo),
> [`Intern4`](https://github.com/Cardiac-Disease-detection-using-ar-vr/Intern4) (Fusion),
> [`Cardio_Tushar`](https://github.com/Cardiac-Disease-detection-using-ar-vr/Cardio_Tushar)
> (Biosensor+Lipid) — and assembled here. Audited and completed end-to-end by
> [Tushar](https://github.com/tushar-2-5) (Intern 3, Biosensor+Lipid) over a
> 2026 winter break, after the original parallel split proved unworkable. See
> [`CONTRIBUTORS.md`](CONTRIBUTORS.md) for per-track ownership and
> [`docs/STATUS.md`](docs/STATUS.md) for the full, dated audit trail of what was
> found broken, what was fixed, and what remains an honest open limitation.

---

## About

| | |
|---|---|
| **Status** | Active — biosensor+lipid baseline, fusion pipeline, and VR scene all deployed and verified; two tracks (ECG, Echo) are early-stage, see [Module status](#module-status) |
| **Stack** | Python (scikit-learn, PyTorch, XGBoost) · A-Frame / WebXR (vanilla JS, no build step) · GitHub Actions → GitHub Pages |
| **License** | [MIT](LICENSE) (code); `heart.glb`'s own license is unconfirmed, see [Known limitations](#known-limitations--read-before-citing-any-number-from-this-repo) |
| **Live demo** | https://cardiac-disease-detection-using-ar-vr.github.io/EchoPulse/ |
| **Team** | 5 parallel internship tracks, audited and completed solo by Tushar (Intern 3) — see [Contributors](#contributors) |
| **Origin** | IIT Internship project, summer–winter 2026 |

## Table of contents

1. [What this is](#what-this-is)
2. [Architecture](#architecture)
3. [Results](#results)
4. [Quick start](#quick-start)
5. [Project structure](#project-structure)
6. [Module status](#module-status)
7. [Known limitations — read before citing any number from this repo](#known-limitations--read-before-citing-any-number-from-this-repo)
8. [Testing & verification](#testing--verification)
9. [Deployment](#deployment)
10. [Roadmap](#roadmap)
11. [Documentation index](#documentation-index)
12. [Contributors](#contributors)
13. [License](#license)

---

## What this is

EchoPulse combines two data modalities to estimate cardiovascular risk, then
renders the result as an interactive 3D heart in the browser (desktop or a
VR headset, no native app required — it's a WebXR page):

- **Wearable biosensor signals** (PPG/ECG from PhysioNet's BIDMC dataset) +
  **clinical/lipid features** (age, blood pressure, cholesterol, lifestyle) →
  a calibrated per-patient risk score (`α₁`), combined with a cross-validated
  model-quality score (`α₂`) via **Dempster-Shafer evidence fusion** into
  `common_alpha`.
- **Echo (ejection-fraction) + ECG** → a separate "Base" risk estimate
  (architecture only — no training data/code for this track currently exists
  in the project; see [Module status](#module-status)).
- **Fusion** → a cross-attention transformer + XGBoost meta-learner that
  stacks Base and Extended scores into one `unified_score`.
- **VR** → an A-Frame/WebXR scene that visualizes any of the above for a
  patient, with a risk gauge, a donut/bar chart, per-patient explainability
  factors, clinical advice, safety flags, and a heart model whose size, color
  and surface pathology (fat nodules, arterial narrowing, tissue mottling)
  scale with the predicted risk — plus a standalone calculator
  (`src/vr/predict.html`) so a new user can enter their own values.

## Architecture

```
┌─────────────────────┐     ┌──────────────────────┐
│  BIDMC PhysioNet     │     │  Clinical risk CSV    │
│  (PPG/ECG, 53 subj.) │     │  (~2,000→6,837 rows)  │
└──────────┬───────────┘     └───────────┬───────────┘
           │  signal processing          │  feature engineering
           │  (HRV/PTT, 18 feats)        │  (31 Z-std features)
           └───────────┬──────────────────┘
                        ▼
        Biosensor + Lipid module (src/biosensor_lipid/)
        constrained Elastic-Net LR + isotonic calibration
        α₁ (per-patient risk)  +  α₂ (CV model-quality scalar)
                        │
                        ▼
          Dempster-Shafer fusion → common_alpha
                        │
     ┌──────────────────┼───────────────────┐
     ▼                  ▼                   ▼
  Echo/ECG "Base"   Fusion (src/fusion/)   VR scene (src/vr/)
  (architecture      cross-attention        risk gauge, donut,
  only — no real     transformer + XGBoost  explainability panel,
  training data)     meta-learner stacker   heart pathology cues
                        │
                        ▼
              results/fusion/unified_scores/*.json
```

## Results

| Metric (Biosensor + Lipid, official reported model) | Value |
|---|---|
| Test AUC | **0.986** |
| Balanced accuracy | 94.2% |
| F1 | 85.7% |
| Brier score | 0.022 |
| Split | subject-grouped, 0 subject overlap train/val/test (asserted in code) |

Full numbers: [`results/biosensor_lipid/validated/metrics.json`](results/biosensor_lipid/validated/metrics.json).
Model/calculator numerically verified identical to the browser-side
reimplementation (max diff 2×10⁻¹² across all 1,026 real test patients) —
see [`src/vr/integration_guide.md`](src/vr/integration_guide.md).

**Read this before quoting the AUC above:** this is leakage-audited pipeline
performance, not confirmed clinical validity. See
[Known limitations](#known-limitations--read-before-citing-any-number-from-this-repo).

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt --break-system-packages   # or inside a venv

# 2. Run the official biosensor+lipid baseline (reproduces the headline AUC)
python scripts/train_validated_baseline.py

# 3. Run the fusion pipeline (combines Base + Extended scores)
python scripts/run_fusion.py

# 4. Run leakage audits
python scripts/check_leakage.py <dataset.parquet>            # per-feature AUC leak scan
python scripts/audit_subject_leakage.py <features.parquet>   # subject-level leak audit

# 5. Serve the VR scene locally
cd src/vr && python -m http.server 8000
# open http://localhost:8000/index.html  (or /predict.html for the calculator)

# 6. Open3D standalone prototype (no browser/WebXR needed)
python vr_prototype/open3d_heart_viewer.py 75                 # interactive window
python vr_prototype/open3d_heart_viewer.py 75 --save out.png  # headless render

# 7. Lint + tests (same as CI)
pytest tests/ -v
ruff check src/biosensor_lipid src/fusion src/ecg scripts tests
```

Or via `make`: `make install`, `make baseline`, `make fusion`, `make vr-serve`,
`make open3d`, `make test`, `make lint`.

The VR scene is also deployed with no setup required — see the live demo
link at the top of this README.

## Project structure

```
echopulse/
├── src/
│   ├── biosensor_lipid/     # feature engineering + model code for the Extended module
│   ├── ecg/                 # ECG track: single-record signal-cleaning scripts (early stage)
│   ├── fusion/              # Dempster-Shafer + transformer/XGBoost fusion pipeline
│   └── vr/                  # WebXR scene, calculator, deployment workflow
│       ├── index.html           # main A-Frame/WebXR VR scene
│       ├── predict.html         # client-side risk calculator (user-entered values)
│       ├── risk_model.json      # exported model weights for in-browser inference
│       ├── patients.json        # 30 held-out demo patients, real scores + explanations
│       ├── models/heart.glb     # 3D heart mesh
│       ├── env/clinical_360.jpg # 360° clinical environment background
│       ├── demo/demo_video.mp4  # recorded walkthrough
│       └── integration_guide.md
├── vr_prototype/             # Open3D standalone prototype (Task 5.1 deliverable)
├── scripts/                  # training, fusion, leakage-audit, data-prep entry points
├── results/                  # metrics, reports, calibration plots, unified scores
│   ├── biosensor_lipid/          # baseline/v6/v7/validated/leakage_audit
│   └── fusion/                   # unified_scores/*.json, models, calibration plots
├── data/                      # base_scores (Echo), extended (clinical) staging data
├── outputs/                   # pipeline run artifacts (models, plots, reports)
├── schemas/                   # JSON schema definitions + examples for each deliverable
├── notebooks/                 # original exploratory notebooks (echo encoder, etc.)
├── tests/                     # automated tests
├── docs/                      # dated audit notes (STATUS.md is the source of truth)
└── .github/workflows/         # CI: auto-deploy src/vr/ to GitHub Pages on push
```

## Module status

| Module | Status | Where |
|---|---|---|
| **Biosensor + Lipid** | Done. Leakage-audited baseline is the official reported result. Client-side calculator verified numerically identical to the trained model. | `src/biosensor_lipid/`, `results/biosensor_lipid/validated/`, `src/vr/predict.html` |
| **Fusion** | Spec-complete (Tasks 4.1–4.6 + 5.3 deliverables all present and verified against real data). Honestly capped: Base and Extended come from disjoint patient populations, so fusion is architecture-complete but not a validated multimodal result. | `src/fusion/`, `results/fusion/` |
| **Echo (ejection fraction)** | Real encoder-training notebooks present (EfficientNet-B3 EF regression, `notebooks/echo/`). Base-model double-softmax bug found and fixed in the pre-computed output scores (EF-threshold agreement 76.3%→81.2%, ECE 0.264→0.037). | `notebooks/echo/`, `data/base_scores/`, `docs/echo.md` |
| **ECG** | Single-record (MIT-BIH #100) signal cleaning — resample, bandpass + notch filter, baseline-wander removal, Z-score normalization — **plus (2026-12-23) real R-peak detection validated against ground-truth annotations (precision/recall/F1 ≈ 0.9996)**. Still no multi-record pipeline, label harmonization, or trained model from anyone yet. | `src/ecg/` |
| **VR** | Deployed and working: patient menu (desktop dropdown + in-headset 3D button menu), risk gauge/donut/bar-chart panels, Clinical vs. Explainability (real per-patient SHAP-style factors) view toggle, risk-scaled heart pathology (size, color, nodules, arterial-narrowing rings, tissue mottling), 360° clinical background, client-side calculator, Open3D standalone prototype, recorded demo video, integration guide, **interaction recording/export (2026-12-25)**. Open: real-headset + cross-browser (Firefox) hardware testing. | `src/vr/`, `vr_prototype/` |

## Known limitations — read before citing any number from this repo

1. **Label circularity in the clinical dataset (confirmed, traced to its
   root cause, not fixable from this data).** Single ordinary features
   (systolic BP alone, cholesterol alone) separate the `cardio` label almost
   perfectly on their own — unrealistic for a genuinely diagnosed outcome.
   Independently re-confirmed with a second, deep (FT-Transformer) model
   architecture, then traced directly to the original raw source file:
   several "lifestyle" features this project's explainability story relies
   on (`heart_disease_risk_score` and 6 others) **do not exist in the raw
   data at all** — they were fabricated during feature engineering, and
   `heart_disease_risk_score` has an exact, zero-overlap statistical split
   against the label (proof, not inference, that it was computed from the
   label). A clean baseline using only the genuinely-real raw columns still
   gets AUC 0.984, above published benchmarks for comparable public data.
   **Report results as "leakage-audited pipeline performance," not validated
   clinical accuracy**, until an independently diagnosed label is available.
   Full audit: [`docs/DATA_INTEGRITY_AUDIT.md`](docs/DATA_INTEGRITY_AUDIT.md),
   full numeric evidence:
   [`results/biosensor_lipid/leakage_audit/REPORT.md`](results/biosensor_lipid/leakage_audit/REPORT.md).
2. **Fusion uses disjoint populations.** Echo/Base (1,288 patients) and
   Biosensor+Lipid/Extended (1,026 patients) are different, unrelated
   people with no shared ground truth. Fusion here demonstrates the
   architecture; no real fusion strategy beats AUROC 0.64 on this data,
   versus 0.986 for the standalone Biosensor+Lipid baseline. Report the
   standalone baseline as the project's validated result.
3. **One coefficient has a clinically backwards sign** (`daily_steps`: more
   steps → model predicts higher risk) — a symptom of limitation 1, not a
   separate bug. Disclosed inline wherever it drives a result.
4. **`heart.glb`** is a single undifferentiated mesh with no confirmed
   license — hover regions in VR are approximate zones, not real anatomy.
5. **Research prototype, not a clinical tool.** Nothing in this repository
   has been validated for, or should be used for, real clinical
   decision-making.

## Testing & verification

- **Numerical cross-verification**, not just unit tests: the browser-side
  JS risk calculator is diffed against the trained sklearn model's own
  output across all 1,026 real test patients (max diff 2×10⁻¹²).
- **Headless-browser testing** (Playwright + Chromium, software-rendered
  WebGL) used to screenshot and pixel-inspect every VR change, including raw
  canvas pixel dumps — not just "it loads" checks.
- **Subject-grouped splitting** asserted in code (`GroupShuffleSplit`,
  0 subject overlap between train/val/test) rather than trusted by
  convention.
- Every bug fix in this repo was root-caused to an actual mechanism before
  being patched — see `docs/STATUS.md` for the specific before/after
  numbers behind each fix.
- **CI** (`.github/workflows/ci.yml`) runs `ruff check` + `pytest` on every
  push/PR. Locally: `make lint` / `make test`, or `pytest tests/ -v`.
- Regression tests pin two real, previously-shipped bugs so they can't
  silently reappear: a truncated calibration-lookup-table export
  (`tests/test_fusion_calibration.py`) and schema drift in fusion's
  official output (`tests/test_schemas.py`, validates
  `schemas/examples/*.json` against `schemas/unified_score.schema.json`).

## Deployment

The VR scene auto-deploys to GitHub Pages on every push to `main` that
touches `src/vr/**` (see
[`.github/workflows/deploy-vr.yml`](.github/workflows/deploy-vr.yml)) — no
backend, no build step; it's a static WebXR page with client-side inference.

## Roadmap

- [ ] Real-headset (Quest/Vive) and cross-browser (Firefox) testing
- [ ] Interaction recording/export inside the VR scene
- [ ] Echo/ECG training code, if paired multimodal data becomes available
- [ ] An independently diagnosed clinical label, to resolve the label-circularity caveat

## Documentation index

| Doc | What it covers |
|---|---|
| [`docs/STATUS.md`](docs/STATUS.md) | Dated, task-by-task audit against the original spec — the source of truth for "is X actually done" |
| [`docs/DATA_INTEGRITY_AUDIT.md`](docs/DATA_INTEGRITY_AUDIT.md) | Standalone writeup of the label-circularity investigation — what was checked, what was found, and why it matters |
| [`docs/biosensor_lipid.md`](docs/biosensor_lipid.md), [`docs/fusion_notes.md`](docs/fusion_notes.md), [`docs/echo.md`](docs/echo.md) | Per-module technical notes |
| [`results/biosensor_lipid/leakage_audit/REPORT.md`](results/biosensor_lipid/leakage_audit/REPORT.md) | Full leakage/circularity investigation and evidence |
| [`results/fusion/README_UNIFIED.md`](results/fusion/README_UNIFIED.md) | Fusion pipeline results and the disjoint-population caveat |
| [`src/vr/README.md`](src/vr/README.md), [`src/vr/integration_guide.md`](src/vr/integration_guide.md) | VR scene usage, deployment, and calculator integration |
| [`vr_prototype/README.md`](vr_prototype/README.md) | Open3D standalone prototype |
| [`schemas/README.md`](schemas/README.md) | JSON Schema definitions for structured outputs (Base score, Unified fusion score) |
| [`CHANGELOG.md`](CHANGELOG.md) | Dated, human-readable summary of substantive changes |
| [`project_postmortem.md`](project_postmortem.md) | Original summer-2026 build: signal processing, scoring formulas, validation suite |

## Contributors

See [`CONTRIBUTORS.md`](CONTRIBUTORS.md) for per-module ownership — who
originally owned each track, and what was fixed, completed, or verified
during the winter-2026 solo audit.

## License

MIT — see [`LICENSE`](LICENSE). The supplied `heart.glb` 3D model's own
license/source is unconfirmed (see Known limitations); treat it separately
from the code's MIT license until that's resolved.
