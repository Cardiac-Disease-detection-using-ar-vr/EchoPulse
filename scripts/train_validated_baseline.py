"""
The OFFICIAL, validated biosensor+lipid result for this project.

This supersedes v6/v7 as the headline number. It fixes the one issue that
*can* be fixed from the data we have (subject-level wearable-sensor leakage,
see results/biosensor_lipid/leakage_audit/REPORT.md) with a subject-grouped
train/val/test split, drops the directly-leaked `heart_disease_risk_score`
feature, calibrates on val, and reports once on a held-out test split.

It does NOT fix, and cannot fix from this data: label circularity (the
`cardio` target looks like a near-deterministic formula over ordinary
clinical features -- see the same report). That remains an open, documented
limitation. Report these numbers as "leakage-audited pipeline performance",
never as "validated clinical accuracy".

Usage:
    python scripts/train_validated_baseline.py <features.parquet> [out_dir]
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, balanced_accuracy_score, f1_score,
                              brier_score_loss, confusion_matrix, precision_score, recall_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

BIO_COLS = ["hr_mean", "hr_std", "hrv_sdnn", "hrv_rmssd", "hrv_pnn50",
            "lf_hf", "resp_rate", "ppg_mean", "ppg_std"]


def subject_groups(f):
    X = f[BIO_COLS].values
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    graph = NearestNeighbors(radius=0.15).fit(Z).radius_neighbors_graph(Z, mode="connectivity")
    _, labels = connected_components(graph, directed=False)
    return labels


def main(features_path: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    f = pd.read_parquet(features_path)
    y = f["target"].values
    f["subject_group"] = subject_groups(f)

    drop_cols = ["patient_id", "target", "split", "subject_group", "heart_disease_risk_score"]
    feat_cols = [c for c in f.columns if c not in drop_cols]
    dummy_cols = [c for c in ["bmi_cat"] if c in feat_cols]
    Xdf = pd.get_dummies(f[feat_cols], columns=dummy_cols, drop_first=True)
    Xf = Xdf.values.astype(float)
    groups = f["subject_group"].values

    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    trainval_idx, test_idx = next(gss1.split(Xf, y, groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.2222, random_state=42)
    tr_idx, val_idx = next(gss2.split(Xf[trainval_idx], y[trainval_idx], groups[trainval_idx]))
    train_idx, val_idx = trainval_idx[tr_idx], trainval_idx[val_idx]

    assert not set(groups[train_idx]) & set(groups[test_idx]), "subject leakage train/test"
    assert not set(groups[train_idx]) & set(groups[val_idx]), "subject leakage train/val"
    assert not set(groups[val_idx]) & set(groups[test_idx]), "subject leakage val/test"

    sc = StandardScaler().fit(Xf[train_idx])
    Xtr, Xv, Xte = sc.transform(Xf[train_idx]), sc.transform(Xf[val_idx]), sc.transform(Xf[test_idx])
    ytr, yv, yte = y[train_idx], y[val_idx], y[test_idx]

    model = LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5).fit(Xtr, ytr)
    val_p = model.predict_proba(Xv)[:, 1]
    test_p = model.predict_proba(Xte)[:, 1]

    calibrator = IsotonicRegression(out_of_bounds="clip").fit(val_p, yv)
    val_cal = calibrator.transform(val_p)
    test_cal = calibrator.transform(test_p)

    best_f1, best_t = 0.0, 0.5
    for t in np.arange(0.05, 0.95, 0.01):
        score = f1_score(yv, (val_cal >= t).astype(int))
        if score > best_f1:
            best_f1, best_t = score, t
    pred_test = (test_cal >= best_t).astype(int)

    metrics = {
        "model": "logistic_regression_subject_grouped_split_v1",
        "n_train": int(len(train_idx)), "n_val": int(len(val_idx)), "n_test": int(len(test_idx)),
        "n_subjects_train": int(len(set(groups[train_idx]))),
        "n_subjects_val": int(len(set(groups[val_idx]))),
        "n_subjects_test": int(len(set(groups[test_idx]))),
        "subject_overlap_check": "passed (0 overlap train/val/test, asserted)",
        "threshold_chosen_on_val": round(float(best_t), 3),
        "val_auc": round(float(roc_auc_score(yv, val_p)), 4),
        "test_auc": round(float(roc_auc_score(yte, test_cal)), 4),
        "test_balanced_accuracy": round(float(balanced_accuracy_score(yte, pred_test)), 4),
        "test_precision": round(float(precision_score(yte, pred_test)), 4),
        "test_recall": round(float(recall_score(yte, pred_test)), 4),
        "test_f1": round(float(f1_score(yte, pred_test)), 4),
        "test_brier": round(float(brier_score_loss(yte, test_cal)), 4),
        "test_confusion_matrix": confusion_matrix(yte, pred_test).tolist(),
        "features_used": list(Xdf.columns),
        "features_dropped_as_leaky": ["heart_disease_risk_score"],
        "LIMITATION_NOT_FIXED": (
            "Label circularity: ordinary single clinical features (systolic_bp, map_bp, "
            "diastolic_bp, cholesterol_mg_dl) individually have AUC 0.86-0.96 against this "
            "target, which is not realistic for a real diagnosed-CVD outcome. The target "
            "looks like a near-deterministic formula over these features. This is NOT fixed "
            "by this script -- see results/biosensor_lipid/leakage_audit/REPORT.md. Report "
            "these numbers as leakage-audited pipeline performance, not validated clinical "
            "accuracy."
        ),
    }

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump({"scaler": sc, "model": model, "calibrator": calibrator,
                 "feature_columns": list(Xdf.columns), "threshold": float(best_t)},
                out / "model_bundle.joblib")

    test_ids = f["patient_id"].values[test_idx]
    pd.DataFrame({
        "patient_id": test_ids, "true_label": yte, "calibrated_score": (test_cal * 100).round(1),
        "predicted_label": pred_test,
    }).to_csv(out / "test_predictions.csv", index=False)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "results/biosensor_lipid/validated"
    main(sys.argv[1], out_dir)
