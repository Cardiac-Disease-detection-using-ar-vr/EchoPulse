# Contributors & Module Ownership

EchoPulse was originally scoped across 5 parallel internship tracks, each
developed in its own repository, then assembled into this monorepo. This
file records who owned what, links each original source repository, and —
since the project was completed and audited solo over winter break 2026 —
who actually finished, fixed, or verified each piece. Git history
(`git log --oneline -- <path>`) has the exact, dated commit trail behind
every claim below.

| Track | Owner | Original repo | Module here | Final status |
|---|---|---|---|---|
| Intern 1 — ECG | **--** | [`Echopulse`](https://github.com/swastikaghosh19/Echopulse) | `src/ecg/` | Real but early-stage: signal-cleaning scripts (resample, bandpass + notch filter, baseline-wander removal, Z-score normalization) on one MIT-BIH record. No peak detection, multi-record pipeline, feature extraction, or trained model exists for this track from anyone. Ported in and documented as-is — see `src/ecg/README.md`. |
| Intern 2 — Echo (ejection fraction) | — | [`INTERN-2`](https://github.com/Cardiac-Disease-detection-using-ar-vr/INTERN-2) | `data/base_scores/`, `notebooks/echo/`, `docs/echo.md` | Real encoder work (EfficientNet-B3 EF regression, notebooks ported in full). A double-softmax bug in the stored output scores was found and fixed by Tushar (winter 2026) — see `docs/STATUS.md`. |
| **Intern 3 — Biosensor + Lipid (Extended)** | **Tushar** | [`Cardio_Tushar`](https://github.com/Cardiac-Disease-detection-using-ar-vr/Cardio_Tushar) | `src/biosensor_lipid/`, `results/biosensor_lipid/` | Built solo, summer 2026: signal processing, feature engineering, the TCN+FT-Transformer hybrid model, the α₁/α₂ Dempster-Shafer scoring formulas, isotonic calibration, a 45-test validation suite (see `project_postmortem.md`). Re-audited solo, winter 2026: found and fixed subject-level wearable-sensor leakage; extended the ECG track with real R-peak detection validated against MIT-BIH ground truth (precision/recall/F1 ≈ 0.9996); investigated, independently re-confirmed with a second deep-learning architecture, and traced to the original raw source file that the clinical label's supporting "lifestyle" features were fabricated post-hoc (not swept under the rug — see `docs/DATA_INTEGRITY_AUDIT.md`); promoted the leakage-audited baseline to the official reported result. |
| **Intern 4 — Fusion** | **Aditi Panda** | [`Intern4`](https://github.com/Cardiac-Disease-detection-using-ar-vr/Intern4) | `src/fusion/`, `results/fusion/` | Original pipeline had a schema-mismatch bug that meant it never ran on real data. Audited, fixed, and completed against the full `INTERN_TASKS.pdf` spec by Tushar (winter 2026) — all Task 4.1–4.6 + 5.3 deliverables present and verified; the disjoint-population limitation is disclosed, not hidden. |
| **Intern 5 — VR / WebXR** | **Prasanna Satla** | *(source repo not separately published — ported in from the working tree)* | `src/vr/`, `vr_prototype/` | Original A-Frame scene existed but covered a fraction of Task 5.1–5.5. Built out, bug-fixed, and deployed to production by Tushar (winter 2026): Open3D prototype, 360° background, in-headset menu, Explainability/SHAP view, demo video, integration guide, client-side risk calculator, GitHub Pages deployment. |

All four published upstream repositories (`Echopulse` for ECG, `INTERN-2`,
`Intern4`, `Cardio_Tushar`) are mirrored into this monorepo in full — their
source code, notebooks, trained model files, and generated reports are all
present here (see the module paths above and `docs/STATUS.md` for an exact
file-by-file account), not just referenced by link.

## Winter 2026 completion note

The project was originally meant to be delivered by five people working in
parallel. In practice, most of those tracks were incomplete or non-functional
when checked against the actual task specification (`INTERN_TASKS.pdf`).
Tushar (Intern 3) audited every track against that spec, fixed what was
genuinely broken (a fusion schema bug, a double-softmax bug, a canvas-
rendering bug), completed what was genuinely missing (VR deliverables,
fusion deliverables), and — where something could not honestly be fixed with
the available data (the Base/Extended disjoint-population problem, the
clinical label's circularity) — documented it clearly instead of reporting
an inflated number. See `docs/STATUS.md` for the full, dated audit trail.
