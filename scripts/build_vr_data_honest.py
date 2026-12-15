"""Rebuild the VR scene's patient list from a leakage-free model, not v7.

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

Usage (from the repository root):
    python scripts/build_vr_data_honest.py results/biosensor_lipid/v6/features.parquet
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

OUT = Path("src/vr/patients.json")
BIO_COLS = ["hr_mean", "hr_std", "hrv_sdnn", "hrv_rmssd", "hrv_pnn50",
            "lf_hf", "resp_rate", "ppg_mean", "ppg_std"]


def subject_groups(f):
    X = f[BIO_COLS].values
    Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
    graph = NearestNeighbors(radius=0.15).fit(Z).radius_neighbors_graph(Z, mode="connectivity")
    _, labels = connected_components(graph, directed=False)
    return labels


def main(features_path: str) -> None:
    f = pd.read_parquet(features_path)
    y = f["target"].values
    f["subject_group"] = subject_groups(f)

    drop_cols = ["patient_id", "target", "split", "subject_group", "heart_disease_risk_score"]
    feat_cols = [c for c in f.columns if c not in drop_cols]
    Xf = pd.get_dummies(f[feat_cols], columns=["bmi_cat"] if "bmi_cat" in feat_cols else [],
                         drop_first=True).values.astype(float)
    groups = f["subject_group"].values

    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    trainval_idx, test_idx = next(gss1.split(Xf, y, groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.2222, random_state=42)
    tr_idx, val_idx = next(gss2.split(Xf[trainval_idx], y[trainval_idx], groups[trainval_idx]))
    train_idx, val_idx = trainval_idx[tr_idx], trainval_idx[val_idx]

    sc = StandardScaler().fit(Xf[train_idx])
    Xtr, Xv, Xte = sc.transform(Xf[train_idx]), sc.transform(Xf[val_idx]), sc.transform(Xf[test_idx])
    ytr, yv = y[train_idx], y[val_idx]

    lr = LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5).fit(Xtr, ytr)
    val_p, test_p = lr.predict_proba(Xv)[:, 1], lr.predict_proba(Xte)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip").fit(val_p, yv)
    test_cal = iso.transform(test_p)

    test_ids = f["patient_id"].values[test_idx]
    test_scores = (test_cal * 100).round(1)

    bands: dict[int, list] = {0: [], 1: [], 2: []}
    order = np.argsort(-np.abs(test_scores - 50))  # mix of clearly-low and clearly-high first
    for i in order:
        score = float(test_scores[i])
        band = 0 if score <= 33 else 1 if score <= 66 else 2
        if len(bands[band]) < 10:
            bands[band].append({
                "id": str(test_ids[i]),
                "score": round(score, 1),
                "model": "biosensor_lipid_subject_grouped_lr (leakage-audited; label-circularity caveat applies)",
            })

    patients = sorted((p for b in bands.values() for p in b), key=lambda p: p["id"])
    OUT.write_text(json.dumps(patients, indent=1))
    print({k: len(v) for k, v in bands.items()}, "written to", OUT)


if __name__ == "__main__":
    main(sys.argv[1])
