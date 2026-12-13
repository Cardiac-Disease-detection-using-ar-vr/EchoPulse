# EchoPulse: cardiac risk prediction with VR visualisation

Research prototype. Not for clinical use.

## Modules

| Module | Location | Status | Contributor |
|---|---|---|---|
| ECG | `src/ecg/` | code missing | to be confirmed |
| Echo | `notebooks/echo/` | notebooks | Vasanth, Amrutha |
| Biosensor + lipid | `src/biosensor_lipid/` | validation script only, training code missing | Tushar |
| Fusion | `src/fusion/`, `scripts/run_fusion.py` | simulated pairing | Aditi Panda |
| VR | `src/vr/` | not started | to be confirmed |

## Setup

    pip install -r requirements.txt
    python scripts/check_leakage.py data/extended/features.parquet
    python scripts/run_fusion.py

Run from the repository root. Data and weights are not in git. Expected layout:

    data/base_scores/*.json
    data/extended_embeddings.csv
    data/extended/{predictions_v6.json, features.parquet,
                   clinical_scoring_results_v6.parquet, isotonic_calibration_frozen.pkl}

## Known issues

1. `heart_disease_risk_score` separates the target perfectly (test AUC 1.0). Remove it and retrain before quoting any biosensor or fusion metric.
2. Two different sets of "v6" result files exist. In one, `common_alpha` has AUC 0.56 against `target`; in the other, 0.987.
3. Echo and biosensor patients are different people. Base probabilities in fusion are simulated from the biosensor model's EF output, so this is not multimodal validation.
4. Fusion's 3-class training labels come from model outputs, and the stacker sees predictions on rows its inputs were trained on.
5. Base score files generated earlier applied softmax twice. The notebook is fixed; the scores need regenerating.
6. Exported base scores come from Echo only.
