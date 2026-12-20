# VR integration guide

How to update the VR scene (`src/vr/index.html`) when a module's output
changes, and how the pieces fit together. For what's done vs. missing
against the task spec, see `docs/STATUS.md`.

## File map

| File | What it is |
|---|---|
| `index.html` | The whole scene: environment, heart, rings, panels, menu, JS |
| `patients.json` | Per-patient risk data shown in the Clinical view |
| `shap_top10.json` | Global SHAP feature importance, Explainability view |
| `models/heart.glb` | The 3D heart mesh |
| `env/clinical_360.jpg` | 360-degree background |
| `README.md` | How to run it locally, known caveats |

## Updating patient data (Clinical view)

1. Retrain/re-run `scripts/train_validated_baseline.py` on the current
   `features.parquet` (always use the subject-grouped split -- see
   `results/biosensor_lipid/leakage_audit/REPORT.md` for why).
2. Run `scripts/build_vr_data_honest.py <features.parquet>` -- this writes a
   new `patients.json` from the held-out test split only (so every score
   shown is a genuine out-of-sample prediction, never a training-set row).
3. Reload `index.html`. No other code change needed -- `patients.json`'s
   schema is `[{id, score, model}, ...]`; `score` is 0-100, `model` is a
   free-text string shown in the right panel's caveat line.
4. If a future version DOES have real Normal/Mild/Severe class
   probabilities and/or an EF prediction again (neither exists today, see
   `docs/STATUS.md`), add `probs: {normal, mild, severe}` and/or `ef` to
   each patient object -- `drawLeft`/`drawRight`/`drawTop` in `index.html`
   already branch on `p.probs` being present vs. absent, so no further
   change is needed for those three panels.

## Updating explainability data

1. Run `scripts/make_shap_panel.py <features.parquet> <model_bundle.joblib>`
   to regenerate `results/biosensor_lipid/validated/shap_top10.json`, then
   copy it to `src/vr/shap_top10.json`.
2. If a trained Echo model or a fusion attention model is ever built, add
   their outputs the same way: write a new JSON next to `shap_top10.json`,
   fetch it near the top of `index.html` (same pattern as the existing
   `fetch('shap_top10.json')`), and add a new branch to `renderPanels()` /
   a new button next to `#viz-mode` rather than overloading the existing
   Explainability view -- keep each data source's panel honestly labelled
   with what model it came from, the way the current one is.

## Updating the heart model

1. Replace `models/heart.glb`. If the new model has separate named nodes
   per chamber (this one doesn't), replace the two invisible hover-hitbox
   spheres (`class="hit clickable"` in the `#heart` entity) with hover
   listeners on the real named nodes instead -- more accurate than the
   current approximate zones.
2. Re-check the bounding box (a `console.log` of
   `mesh.getObject3D('mesh').geometry.boundingBox` after `model-loaded`
   fires is enough) and adjust `#heart`'s `scale`/`position` and the
   pathology-cue nodule/ring coordinates in `updatePathology()` if the new
   model's proportions differ a lot from the current one.

## Testing before you push

There's no CI here. Before committing a change to `index.html`:

```bash
cd src/vr && python -m http.server 8000
```

Open `http://localhost:8000`, and check: patient dropdown AND the in-scene
menu buttons (Prev/Normal/Mild/Severe/Next) both switch patients, the heart
colour/size/nodules/rings update, the View toggle swaps Clinical/
Explainability panels, and the browser console has no errors (F12 ->
Console). If you only have a sandboxed/offline environment to test in (no
access to `cdnjs.cloudflare.com`), you can `npm i aframe@1.5.0` locally and
swap the `<script src>` for the local copy temporarily to test offline, then
revert before committing.

## Deployment (WebXR, scalable — no backend needed)

This scene is a fully static site (one `index.html` + relative asset paths),
so it deploys as-is to any static host. WebXR requires HTTPS, so GitHub Pages
(which is HTTPS by default and free) is set up via
`.github/workflows/deploy-vr.yml`: every push to `main` that touches
`src/vr/**` redeploys automatically — no server, no build step, scales to
any number of concurrent VR/mobile viewers since it's just static files
served off a CDN.

**One-time setup (repo owner, GitHub web UI):** Settings → Pages → Source:
"GitHub Actions". After that, every push publishes to
`https://<org>.github.io/echopulse/` (or whatever the repo's Pages URL is).

**Using it:**
- Desktop browser: open the Pages URL directly.
- Quest / phone-in-headset: open the same URL in the headset's browser —
  the "Enter VR" button A-Frame adds automatically will appear once WebXR
  is detected.
- A loading screen with a progress bar now covers the ~4MB `heart.glb`
  fetch (important on slower mobile/Quest connections) with a 15s watchdog
  so a slow asset never leaves a viewer stuck on a blank screen.

**Scaling beyond a static demo:** since there's no backend, there's nothing
to scale server-side — the only growth path is adding real per-patient data
(already handled: `patients.json`/`shap_top10.json` are just static files
regenerated by `scripts/build_vr_data_honest.py` / `scripts/make_shap_panel.py`
and redeployed the same way).

## User-entered risk calculator (predict.html)

`src/vr/predict.html` lets a visitor type in their own clinical/lifestyle
values (and optional wearable-sensor values) and get a real risk score
computed **entirely client-side** — no backend, nothing sent anywhere.

How it works: `risk_model.json` is a plain export of
`results/biosensor_lipid/validated/model_bundle.joblib` (scaler mean/scale,
logistic regression coefficients + intercept, isotonic calibration
thresholds, decision threshold) — exported once via a small inline Python
snippet, not auto-regenerated by a script yet. If the model is retrained,
re-export it the same way (dump `scaler.mean_`, `scaler.scale_`,
`model.coef_[0]`, `model.intercept_[0]`, `calibrator.X_thresholds_`,
`calibrator.y_thresholds_`, `threshold`, `feature_columns` to JSON).

**Verified 2026-12-19:** replicated the exact JS math in Python and ran it
against all 1026 real held-out test patients from `features.parquet`,
comparing against `model_bundle`'s own `.predict_proba()` +
`calibrator.predict()`. Max absolute difference in the final 0-100 risk
score across all 1026 patients: **2e-12** (floating-point noise only) —
the client-side calculator is numerically exact, not an approximation.

Also verified the derived features: `map_bp` and `pp` formulas match the
training data exactly (diff ~1e-14, i.e. exact). `bmi_cat` thresholds
(<18.5 / 18.5-25 / 25-30 / 30+) match training data for 97.6% of rows
(6674/6837) — the remaining 2.4% near the 25/30 boundaries don't follow a
clean threshold rule in the source data (likely noise from however the
original dataset was generated), so a BMI exactly at a boundary may get a
slightly different category here than an apparently-identical training
row did. `bmi_cat`'s coefficients are small (0.06-0.17), so this has
negligible effect on the output score, but it's disclosed here rather than
silently assumed exact.

Any wearable field left blank uses the training population's mean (clearly
disclosed in the UI, not silently substituted).

Submitting the form links to `index.html?custom_score=NN&custom_label=X`,
which injects the entered score as a "Your input" entry at the top of the
patient list in the VR scene — same pathology-cue visuals (heart size,
nodules, rings) as a real held-out patient, clearly labeled as user-entered
rather than a dataset patient.

Same circularity/leakage caveats as the rest of this module apply — the
calculator demonstrates the validated, leakage-free pipeline, not a real
clinical diagnosis.
