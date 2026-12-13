# Figures and reports

Copied from the original repositories. They were not regenerated.

| File | Module | Note |
|---|---|---|
| `echo/encoder_results.png` | Echo | EF regression |
| `ecg/integrated_gradients_ecg.png`, `ecg/shap_ecg_global.png` | ECG (plotted by the Echo/fusion notebook) | attributions over embedding dimensions, not ECG leads |
| `biosensor_lipid/performance_analysis_v6.png` | Biosensor + lipid | affected by the leakage in the main README |
| `fusion/` | Fusion | simulated pairing; also affected by the leakage |

Not included: Echo Grad-CAM images, which contain EchoNet-Dynamic frames. Check the dataset terms before copying or publishing them.

`biosensor_lipid/baseline/` is new: produced by `scripts/train_biosensor_baseline.py`
with `heart_disease_risk_score` removed. See `docs/STATUS.md` for the caveat on the data.
