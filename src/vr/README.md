# VR scene (prototype)

    cd src/vr
    python -m http.server 8000

Open http://localhost:8000. Change patient with the dropdown, the N key, or by
clicking the heart (controller trigger in VR). A headset needs HTTPS, not plain HTTP.

Regenerate `patients.json` from the repository root: `python scripts/build_vr_data_honest.py`
(see "Data source" below — `scripts/build_vr_data.py` is the old, superseded
script; don't use it).

For current, accurate status of every VR task (what's done, what's partial,
what's blocked on hardware), see the "VR" section of `docs/STATUS.md` — this
file's own status notes below predate most of that work and are kept only
for the data-source history they describe.


## Heart model

The heart in `models/heart.glb` is a 3D asset the team supplied. It renders a recognisable
anatomical heart (ventricles, atria, aorta, pulmonary artery, vena cava) but it ships as a
single mesh with no separate nodes per chamber, and we have no license/source info for it —
treat it as a visual placeholder, not a verified clinical/anatomical reference. The two hover
zones ("Great vessels" and "Atria and ventricles") are approximate invisible regions over the
mesh, not real per-chamber detection: the biosensor+lipid model only outputs one overall risk
score, so we do not show fabricated per-chamber diagnoses.


## Data source (updated 2026-12-15)

`patients.json` is now built by `scripts/build_vr_data_honest.py`, not the old
`build_vr_data.py` (which read v7's predictions). The honest builder: (1) uses a
subject-grouped train/val/test split so no real BIDMC subject's wearable data
crosses a split boundary, and (2) only shows patients from the held-out test
split, so every score shown is a genuine out-of-sample prediction. It does not
show a 3-class probability breakdown or an EF prediction, because we have no
training code for the model that produced those in v7 -- showing them again
here would mean re-using unverified numbers. The underlying label circularity
issue (results/biosensor_lipid/leakage_audit/REPORT.md) is NOT fixed by this
-- the scores are an honestly-evaluated prediction of a label that is itself
not clinically validated. Say that explicitly if asked about these numbers.
