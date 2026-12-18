"""
Compute real SHAP global feature importance for the validated biosensor+lipid
model (results/biosensor_lipid/validated/model_bundle.joblib), for the VR
scene's "Explainability" view (src/vr/shap_top10.json).

This is the ONLY explainability asset in the project backed by an actually
trained, validated model. Grad-CAM (Echo) and attention-weight graphs
(fusion) are NOT generated here or anywhere in this project, because no
trained Echo or fusion-attention model exists -- see docs/STATUS.md.

Usage:
    python scripts/make_shap_panel.py results/biosensor_lipid/v6/features.parquet \
        results/biosensor_lipid/validated/model_bundle.joblib \
        [out_json] [n_top]
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
import shap


def main(features_path, bundle_path, out_json="results/biosensor_lipid/validated/shap_top10.json", n_top=10):
    bundle = joblib.load(bundle_path)
    cols = bundle["feature_columns"]

    f = pd.read_parquet(features_path)
    drop = ["patient_id", "target", "split", "heart_disease_risk_score"]
    dummy_cols = [c for c in ["bmi_cat"] if c in f.columns]
    Xdf = pd.get_dummies(f[[c for c in f.columns if c not in drop]], columns=dummy_cols, drop_first=True)
    Xdf = Xdf.reindex(columns=cols, fill_value=0)
    X = bundle["scaler"].transform(Xdf.values.astype(float))

    explainer = shap.LinearExplainer(bundle["model"], X[:500])
    sv = explainer(X[:800])
    mean_abs = np.abs(sv.values).mean(axis=0)
    order = np.argsort(-mean_abs)[:n_top]
    top = [{"feature": cols[i], "importance": float(mean_abs[i])} for i in order]

    with open(out_json, "w") as fh:
        json.dump(top, fh, indent=2)
    print(json.dumps(top, indent=2))
    return top


if __name__ == "__main__":
    args = sys.argv[1:]
    main(*args)
