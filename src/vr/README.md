# VR scene (prototype)

    cd src/vr
    python -m http.server 8000

Open http://localhost:8000. Change patient with the dropdown, the N key, or by
clicking the heart (controller trigger in VR). A headset needs HTTPS, not plain HTTP.

Regenerate `patients.json` from the repository root: `python scripts/build_vr_data.py`.

Done: risk-coloured placeholder heart, score panel, patient switching.
Not done: real heart mesh, base and unified panels, SHAP charts, Grad-CAM,
attention graph, Open3D prototype, HTTPS deployment, demo video. Headset untested.


## Heart model

The heart in `models/heart.glb` is a 3D asset the team supplied. It renders a recognisable
anatomical heart (ventricles, atria, aorta, pulmonary artery, vena cava) but it ships as a
single mesh with no separate nodes per chamber, and we have no license/source info for it —
treat it as a visual placeholder, not a verified clinical/anatomical reference. The two hover
zones ("Great vessels" and "Atria and ventricles") are approximate invisible regions over the
mesh, not real per-chamber detection: the biosensor+lipid model only outputs one overall risk
score, so we do not show fabricated per-chamber diagnoses.
