"""Leakage-free tabular baseline for the biosensor + lipid module.

Fits on the train split, chooses the model, calibrator and threshold on the
validation split, and reports once on the test split.

Usage: python scripts/train_biosensor_baseline.py data/extended/features.parquet
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LEAKY = ["heart_disease_risk_score"]
OUT = Path("results/biosensor_lipid/baseline")


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error of the positive-class probability."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def main(path: str) -> None:
    """Train, evaluate and export."""
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(path)
    feats = [c for c in df.columns if c not in ["patient_id", "target", "split", *LEAKY]]
    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "xgboost": xgb.XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.03,
                                     subsample=0.8, colsample_bytree=0.8, random_state=42),
    }
    val_auc = {}
    for name, m in models.items():
        m.fit(tr[feats], tr["target"])
        val_auc[name] = roc_auc_score(va["target"], m.predict_proba(va[feats])[:, 1])
    best = max(val_auc, key=val_auc.get)

    metrics = {"features_used": len(feats), "removed": LEAKY, "selected_on_val": best,
               "n_test": len(te), "n_test_positive": int(te["target"].sum()), "models": {}}
    for name, m in models.items():
        cal = IsotonicRegression(out_of_bounds="clip").fit(m.predict_proba(va[feats])[:, 1], va["target"])
        pv = cal.predict(m.predict_proba(va[feats])[:, 1])
        thr = max(np.unique(pv), key=lambda t: balanced_accuracy_score(va["target"], pv >= t))
        p = cal.predict(m.predict_proba(te[feats])[:, 1])
        y, pred = te["target"].to_numpy(), (p >= thr).astype(int)
        metrics["models"][name] = {k: round(float(v), 4) for k, v in {
            "val_auc": val_auc[name], "test_auc": roc_auc_score(y, p),
            "test_average_precision": average_precision_score(y, p),
            "balanced_accuracy": balanced_accuracy_score(y, pred), "f1": f1_score(y, pred),
            "brier": brier_score_loss(y, p), "ece": ece(y, p), "threshold": thr}.items()}
        metrics["models"][name]["confusion_matrix"] = confusion_matrix(y, pred).tolist()
        if name == best:
            scores = [{"patient_id": i, "high_risk_probability": round(float(v), 4),
                       "risk_score": int(round(float(v) * 100))} for i, v in zip(te["patient_id"], p)]
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (OUT / "extended_score_baseline.json").write_text(json.dumps(scores, indent=1))

    # TreeSHAP values from XGBoost on the test split
    contrib = models["xgboost"].get_booster().predict(xgb.DMatrix(te[feats]), pred_contribs=True)
    imp = pd.Series(np.abs(contrib[:, :-1]).mean(0), index=feats).sort_values(ascending=False)
    imp.to_csv(OUT / "feature_importance.csv", header=["mean_abs_shap"])
    ax = imp.head(15)[::-1].plot.barh(figsize=(8, 6))
    ax.set_xlabel("mean |SHAP value| (log-odds)")
    ax.set_title("XGBoost baseline, test split")
    plt.tight_layout()
    plt.savefig(OUT / "shap_summary.png", dpi=150)
    print(json.dumps(metrics, indent=1))
    print(imp.head(6))


if __name__ == "__main__":
    main(sys.argv[1])
