# Contributors & Module Ownership

EchoPulse was originally scoped across 5 parallel internship tracks. This
file records who owned what, and — since the project was completed and
audited solo over winter break 2026 — who actually finished, fixed, or
verified each piece. Git history (`git log --oneline -- <path>`) has the
exact, dated commit trail behind every claim below.

| Track | Original owner | Module | Final status |
|---|---|---|---|
| Intern 1 | ECG | `src/ecg/` | Not started by anyone — no training code was ever produced in any of the original source repositories. Documented honestly rather than left silent. |
| Intern 2 | Echo (ejection fraction) | `data/base_scores/`, `docs/echo.md` | Pre-computed scores only (no training code in this repo). A real double-softmax bug in the stored scores was found and fixed by Tushar (winter 2026) — see `docs/STATUS.md`. |
| Intern 3 | — | (tabular DL scaffolding in `requirements.txt`) | Not a separate deliverable in the final repo; superseded by the Biosensor+Lipid module below. |
| **Intern 4** | **Aditi Panda** | `src/fusion/`, `results/fusion/` | Original pipeline had a schema-mismatch bug that meant it never ran on real data. Audited, fixed, and completed against the full `INTERN_TASKS.pdf` spec by Tushar (winter 2026) — all Task 4.1–4.6 + 5.3 deliverables present and verified; the disjoint-population limitation is disclosed, not hidden. |
| **Intern 5** | **Prasanna Satla** | `src/vr/`, `vr_prototype/` | Original A-Frame scene existed but covered a fraction of Task 5.1–5.5. Built out, bug-fixed, and deployed to production by Tushar (winter 2026): Open3D prototype, 360° background, in-headset menu, Explainability/SHAP view, demo video, integration guide, client-side risk calculator, GitHub Pages deployment. |
| **(own track)** | **Tushar** | `src/biosensor_lipid/`, `results/biosensor_lipid/` | Built solo, summer 2026 (see `project_postmortem.md`). Re-audited solo, winter 2026: found and fixed subject-level wearable-sensor leakage; investigated and confirmed (not swept under the rug) that the clinical label itself is likely circular/synthetic; promoted the leakage-audited baseline to the official reported result. |

## Winter 2026 completion note

The project was originally meant to be delivered by five people working in
parallel. In practice, most of those tracks were incomplete or non-functional
when checked against the actual task specification (`INTERN_TASKS.pdf`).
Tushar audited every track against that spec, fixed what was genuinely
broken (schema bugs, a double-softmax bug, a canvas-rendering bug), completed
what was genuinely missing (VR deliverables, fusion deliverables), and — where
something could not honestly be fixed with the available data (the Base/
Extended disjoint-population problem, the clinical label's circularity) —
documented it clearly instead of reporting an inflated number. See
`docs/STATUS.md` for the full, dated audit trail.
