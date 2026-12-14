# VR scene (prototype)

    cd src/vr
    python -m http.server 8000

Open http://localhost:8000. Change patient with the dropdown, the N key, or by
clicking the heart (controller trigger in VR). A headset needs HTTPS, not plain HTTP.

Regenerate `patients.json` from the repository root: `python scripts/build_vr_data.py`.

Done: risk-coloured placeholder heart, score panel, patient switching.
Not done: real heart mesh, base and unified panels, SHAP charts, Grad-CAM,
attention graph, Open3D prototype, HTTPS deployment, demo video. Headset untested.
