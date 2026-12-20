"""Rebuild the VR scene's patient list from the official validated model.

v7 (and the old build_vr_data.py that read it) inherited two confirmed data
problems -- see results/biosensor_lipid/leakage_audit/REPORT.md:
  1. Wearable-sensor leakage: the same 53 real subjects' biosensor data leaked
     across train/val/test (fixed here with a subject-grouped split).
  2. Label circularity: the "cardio" target is near-deterministic from
     ordinary clinical features alone. This is NOT fixable from this data, so
     the risk scores below are still not a validated clinical result -- they
     are only guaranteed to be an honestly out-of-sample prediction (the VR
     demo only shows patients whose subject-group was held out in test).

There is no EF or 3-class (normal/mild/severe probability) model available
for the biosensor module -- v7's "ef_prediction" and per-class probabilities
came from a model we don't have training code for. So this script shows a
single calibrated risk probability instead of fabricating those numbers.

2026-12-20 update: loads the single official model bundle
(results/biosensor_lipid/validated/model_bundle.joblib -- the same one
src/vr/predict.html uses) instead of retraining a fresh model here, so the
VR scene and the risk calculator are guaranteed to agree. Also computes each
patient's real top contributing factors (coef * standardized value) and a
rule-based clinical-advice blurb per risk band, so the VR scene's
"Class probabilities unavailable" panel has real honest content instead of
being mostly blank.

Usage (from the repository root):
    python scripts/build_vr_data_honest.py results/biosensor_lipid/v6/features.parquet
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import NearestNeighbors

OUT = Path("src/vr/patients.json")
BUNDLE_PATH = Path("results/biosensor_lipid/validated/model_bundle.joblib")
BIO_COLS = ["hr_mean", "hr_std", "hrv_sdnn", "hrv_rmssd", "hrv_pnn50",
            "lf_hf", "resp_rate", "ppg_mean", "ppg_std"]

FRIENDLY_NAMES = {
    "age": "Age", "bmi": "BMI", "systolic_bp": "Systolic BP", "diastolic_bp": "Diastolic BP",
    "cholesterol_mg_dl": "Cholesterol", "resting_heart_rate": "Resting heart rate",
    "smoking_num": "Smoking", "daily_steps": "Daily steps", "stress_level": "Stress level",
    "physical_activity_hours_per_week": "Physical activity", "sleep_hours": "Sleep",
    "fam_hist": "Family history", "diet_quality_score": "Diet quality",
    "alcohol_units_per_week": "Alcohol use", "map_bp": "Mean arterial pressure", "pp": "Pulse pressure",
    "hr_mean": "Mean heart rate", "hr_std": "HR variability",
    "hrv_sdnn": "HRV SDNN", "hrv_rmssd": "HRV RMSSD", "hrv_pnn50": "HRV pNN50",
    "lf_hf": "LF/HF ratio", "resp_rate": "Respiration rate", "ecg_hr": "ECG heart rate",
    "ppg_mean": "PPG mean", "ppg_std": "PPG std dev", "ppg_range": "PPG range",
    "resp_std": "Respiration std dev",
}

ADVICE = {
    0: [  # Normal
        "Maintain current activity level and sleep habits.",
        "Routine annual lipid panel and blood pressure check recommended.",
        "No urgent action indicated by this screen; continue standard preventive care.",
    ],
    1: [  # Mild
        "Discuss modifiable risk factors (diet, activity, smoking, sleep) with a clinician.",
        "Repeat lipid panel and blood pressure measurement within the next 3-6 months.",
        "Consider a cardiology referral if family history or other risk factors are also present.",
    ],
    2: [  # Severe
        "Clinical follow-up recommended -- do not rely on this screen alone.",
        "If accompanied by chest pain, shortness of breath, or fainting, seek urgent care immediately.",
        "A full clinical workup (ECG, echocardiogram, lipid panel) is warranted given this result.",
    ],
}


def subject_groups(f):
    X = f[BIO_COLS].values
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    graph = NearestNeighbors(radius=0.15).fit(Z).radius_neighbors_graph(Z, mode="connectivity")
    _, labels = connected_components(graph, directed=False)
    return labels


def band_of(score):
    return 0 if score <= 33 else 1 if score <= 66 else 2


def main(features_path: str) -> None:
    f = pd.read_parquet(features_path)
    bundle = joblib.load(BUNDLE_PATH)
    feat_cols, scaler, model, calibrator = (
        bundle["feature_columns"], bundle["scaler"], bundle["model"], bundle["calibrator"])

    # Recompute the exact same subject-grouped test split used to produce
    # model_bundle.joblib (train_validated_baseline.py), so "held-out" here
    # really means held out from this specific model's own training.
    from sklearn.model_selection import GroupShuffleSplit
    y = f["target"].values
    f["subject_group"] = subject_groups(f)
    drop_cols = ["patient_id", "target", "split", "subject_group", "heart_disease_risk_score"]
    src_cols = [c for c in f.columns if c not in drop_cols]
    Xdf_full = pd.get_dummies(f[src_cols], columns=["bmi_cat"] if "bmi_cat" in src_cols else [],
                               drop_first=True)
    Xdf_full = Xdf_full.reindex(columns=feat_cols, fill_value=0)
    groups = f["subject_group"].values

    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    trainval_idx, test_idx = next(gss1.split(Xdf_full.values, y, groups))

    Xte = Xdf_full.values[test_idx].astype(float)
    Xte_scaled = scaler.transform(Xte)
    raw_p = model.predict_proba(Xte_scaled)[:, 1]
    test_cal = calibrator.predict(raw_p)

    test_ids = f["patient_id"].values[test_idx]
    test_scores = (test_cal * 100).round(1)
    coef = model.coef_[0]

    bands: dict[int, list] = {0: [], 1: [], 2: []}
    order = np.argsort(-np.abs(test_scores - 50))  # mix of clearly-low and clearly-high first
    for i in order:
        score = float(test_scores[i])
        b = band_of(score)
        if len(bands[b]) < 10:
            xs = Xte_scaled[i]
            contribs = sorted(
                ((name, xs[j] * coef[j]) for j, name in enumerate(feat_cols)
                 if not name.startswith("bmi_cat")),
                key=lambda t: -abs(t[1]),
            )[:5]
            factors = [
                {"name": FRIENDLY_NAMES.get(name, name), "direction": "raises" if c > 0 else "lowers"}
                for name, c in contribs
            ]
            bands[b].append({
                "id": str(test_ids[i]),
                "score": round(score, 1),
                "model": "biosensor_lipid_subject_grouped_lr (leakage-audited; label-circularity caveat applies)",
                "factors": factors,
                "advice": ADVICE[b],
                "threshold": round(float(bundle["threshold"]) * 100, 1),
                "flagged_elevated": bool(raw_p[i] >= bundle["threshold"]),
            })

    patients = sorted((p for blist in bands.values() for p in blist), key=lambda p: p["id"])
    OUT.write_text(json.dumps(patients, indent=1))
    print({k: len(v) for k, v in bands.items()}, "written to", OUT)


if __name__ == "__main__":
    main(sys.argv[1])
