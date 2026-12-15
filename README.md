# EchoPulse — Cardiac Risk Prediction + VR Visualization

Multi-modal cardiac risk project (summer internship, continued over winter break).
Pipeline: ECG+Echo (Base) + Biosensor+Lipid (Extended) → Fusion (Unified) → VR
visualization. Originally split across three interns' repos; reorganized here
into one repo so it can be finished by one person.

> **This README was accidentally emptied by a web-upload commit on 2026-12-13
> and has been rebuilt from the project history. If anything below looks wrong,
> fix it directly rather than re-uploading files through the GitHub website —
> web uploads don't go through `.gitignore` and have twice dumped large raw
> files into the repo root (see `results/biosensor_lipid/v6/`).**

## Module status

| Module | Status | Where |
|---|---|---|
| ECG | Not started — training code was never present in any of the 3 original repos | — |
| Echo | Encoder notebooks ported, one notebook (06) missing, a double-softmax bug fixed | `notebooks/echo/`, `src/echo` (missing) |
| Biosensor + Lipid | v7 results in, leakage-free baseline done, but see "Known issues" — label/data validity is the real blocker | `src/biosensor_lipid/`, `results/biosensor_lipid/` |
| Fusion | Code ported and re-verified to reproduce prior numbers, but depends on the biosensor module's output, so inherits its issues | `src/fusion/`, `scripts/run_fusion.py` |
| VR | Basic A-Frame/WebXR scene working: patient dropdown, score panel, hover labels, 3D heart model (uploaded `.glb`, risk shown as a colour ring). No charts, no deployment, no demo video yet | `src/vr/` |

## Setup

```bash
pip install -r requirements.txt --break-system-packages   # or a venv
python scripts/run_fusion.py                               # fusion pipeline
python scripts/check_leakage.py <dataset.parquet>           # per-feature AUC leak scan
python scripts/audit_subject_leakage.py <features.parquet>  # subject-level leak audit
cd src/vr && python -m http.server 8000                     # VR demo at localhost:8000
```

## Known issues

1. `heart_disease_risk_score` in the original `fusion_dataset.csv` gives AUC ≈ 1.0
   on its own — a direct leak. Already dropped everywhere it's used for modeling.
2. Earlier "v6" result files disagreed with each other (`common_alpha` AUC 0.56 in
   one file vs 0.987 in another for what should be the same model). Superseded by
   v7, which is internally consistent (`alpha1` and `common_alpha` both ≈ 0.98).
3. Echo and biosensor data come from different, unrelated patient pools — fusion
   between them is a simulated pairing, not true multimodal validation.
4. **Wearable-sensor leakage across train/val/test — confirmed and fixed.** Only
   53 real BIDMC subjects exist in the biosensor data; they were tiled onto all
   6837 clinical rows (53 groups of 129 rows each). The published v6 split let
   95% of those groups span train/val/test, inflating the reported AUC.
   `scripts/audit_subject_leakage.py` fixes this with a subject-grouped split.
5. **Label circularity — confirmed, not fixable from the current data.** Even
   with issue 4 fixed and `heart_disease_risk_score` dropped, ordinary single
   features still separate the `cardio` target almost perfectly (systolic BP
   alone: AUC 0.96, cholesterol alone: 0.92, etc.) — real BP/cholesterol do not
   predict diagnosed CVD this well on their own. The label looks like a
   near-deterministic formula over these same features, not an independent
   clinical outcome. Full writeup: `results/biosensor_lipid/leakage_audit/REPORT.md`.
   **Do not report AUC/accuracy numbers from this project as real clinical
   performance without this caveat.**
6. The VR heart model (`src/vr/models/heart.glb`) was supplied without a known
   license/source and is a single undifferentiated mesh (no per-chamber nodes),
   so hover "regions" are approximate invisible zones, not real anatomy lookup.

## Contributors

Biosensor + Lipid: Tushar. ECG, Echo, Fusion, VR: originally split across other
interns' repos, now being finished by Tushar over winter break.
