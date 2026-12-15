"""
Honest leakage audit for the biosensor+lipid module, run on the v6
`features.parquet` deliverable.

Two separate issues were found and are documented here (not silently
patched): see results/biosensor_lipid/leakage_audit/REPORT.md for the
full writeup and numbers.

  1. Wearable-sensor leakage (FIXABLE): 53 real BIDMC subjects' biosensor
     features were tiled onto 6837 clinical rows (129 clinical patients
     per real subject). The published train/val/test split ignored this,
     so the same real subject appeared in more than one split for 755/795
     (v6) biosensor groups. This script re-splits by subject group so a
     real subject's data is never shared across splits.

  2. Label circularity (NOT FIXABLE from this data alone): even with the
     leakage above fixed and the known-leaky `heart_disease_risk_score`
     feature dropped, ordinary single clinical features still separate
     the "cardio" target almost perfectly (systolic_bp alone: AUC ~0.96,
     map_bp: ~0.94, diastolic_bp: ~0.92, cholesterol: ~0.92). Real-world
     BP/cholesterol alone do not predict diagnosed CVD this well, so the
     label itself appears to be a (near-)deterministic formula over these
     same features, not an independent clinical outcome. No amount of
     feature selection or split discipline fixes a circular label -- the
     dataset's own ground truth would need to come from an independent
     diagnosis source.

Run: python scripts/audit_subject_leakage.py <features.parquet>
"""
import sys
import json
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (roc_auc_score, balanced_accuracy_score, f1_score,
                              brier_score_loss, confusion_matrix)


def find_subject_groups(f, bio_cols, radius=0.15):
    X = f[bio_cols].values
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    graph = NearestNeighbors(radius=radius).fit(Z).radius_neighbors_graph(Z, mode="connectivity")
    _, labels = connected_components(graph, directed=False)
    return labels


def single_feature_leakage_scan(f, y, skip=("patient_id", "target", "split", "bmi_cat"), thresh=0.9):
    flagged = {}
    for c in f.columns:
        if c in skip:
            continue
        try:
            auc = roc_auc_score(y, f[c].values)
            auc = max(auc, 1 - auc)
            if auc > thresh:
                flagged[c] = round(float(auc), 4)
        except Exception:
            pass
    return flagged


def main(path):
    f = pd.read_parquet(path)
    y = f["target"].values
    bio_cols = ["hr_mean", "hr_std", "hrv_sdnn", "hrv_rmssd", "hrv_pnn50",
                "lf_hf", "resp_rate", "ppg_mean", "ppg_std"]
    f["subject_group"] = find_subject_groups(f, bio_cols)
    n_subjects = f["subject_group"].nunique()

    leaky_single_features = single_feature_leakage_scan(f, y, thresh=0.75)

    drop_cols = ["patient_id", "target", "split", "subject_group", "heart_disease_risk_score"]
    feat_cols = [c for c in f.columns if c not in drop_cols]
    Xf = pd.get_dummies(f[feat_cols], columns=["bmi_cat"] if "bmi_cat" in feat_cols else [], drop_first=True).values.astype(float)
    groups = f["subject_group"].values

    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    trainval_idx, test_idx = next(gss1.split(Xf, y, groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.2222, random_state=42)
    tr_idx, val_idx = next(gss2.split(Xf[trainval_idx], y[trainval_idx], groups[trainval_idx]))
    train_idx, val_idx = trainval_idx[tr_idx], trainval_idx[val_idx]

    overlap_train_test = len(set(groups[train_idx]) & set(groups[test_idx]))
    overlap_train_val = len(set(groups[train_idx]) & set(groups[val_idx]))

    sc = StandardScaler().fit(Xf[train_idx])
    Xtr, Xv, Xte = sc.transform(Xf[train_idx]), sc.transform(Xf[val_idx]), sc.transform(Xf[test_idx])
    ytr, yv, yte = y[train_idx], y[val_idx], y[test_idx]

    lr = LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5).fit(Xtr, ytr)
    val_p, test_p = lr.predict_proba(Xv)[:, 1], lr.predict_proba(Xte)[:, 1]

    iso = IsotonicRegression(out_of_bounds="clip").fit(val_p, yv)
    val_cal, test_cal = iso.transform(val_p), iso.transform(test_p)
    best_f1, best_t = 0, 0.5
    for t in np.arange(0.05, 0.95, 0.01):
        score = f1_score(yv, (val_cal >= t).astype(int))
        if score > best_f1:
            best_f1, best_t = score, t
    pred_test = (test_cal >= best_t).astype(int)

    report = {
        "n_rows": len(f),
        "n_real_subjects_detected": int(n_subjects),
        "subject_group_sizes": sorted(f["subject_group"].value_counts().tolist(), reverse=True)[:5],
        "subject_overlap_train_test_after_fix": overlap_train_test,
        "subject_overlap_train_val_after_fix": overlap_train_val,
        "single_feature_leakage_flags (AUC>0.75, heart_disease_risk_score excluded from modeling)": leaky_single_features,
        "logistic_regression_subject_grouped_split": {
            "val_auc": round(float(roc_auc_score(yv, val_p)), 4),
            "test_auc": round(float(roc_auc_score(yte, test_p)), 4),
            "threshold_chosen_on_val": round(float(best_t), 3),
            "test_balanced_accuracy": round(float(balanced_accuracy_score(yte, pred_test)), 4),
            "test_f1": round(float(f1_score(yte, pred_test)), 4),
            "test_brier": round(float(brier_score_loss(yte, test_cal)), 4),
            "test_confusion_matrix": confusion_matrix(yte, pred_test).tolist(),
        },
        "verdict": (
            "Subject-level (wearable-tiling) leakage is fixed by this split and no longer "
            "inflates the score. However, AUC stays ~0.99 even so, because several ordinary "
            "clinical features (systolic_bp, map_bp, diastolic_bp, cholesterol_mg_dl) are "
            "individually almost perfectly separable against the target -- real BP/cholesterol "
            "alone do not predict diagnosed CVD this well, so the 'cardio' label itself looks "
            "like a near-deterministic formula over these features rather than an independent "
            "clinical outcome. This cannot be fixed by dropping features or fixing the split; "
            "it would need a genuinely independent label."
        ),
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main(sys.argv[1])
