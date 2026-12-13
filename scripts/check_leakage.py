"""Flag features that almost perfectly predict the target on their own.
Usage: python scripts/check_leakage.py data/extended/features.parquet
"""
import sys
import pandas as pd
from sklearn.metrics import roc_auc_score

df = pd.read_parquet(sys.argv[1])
test = df[df["split"] == "test"]
bad = []
for col in df.columns.drop(["patient_id", "target", "split"]):
    auc = roc_auc_score(test["target"], test[col])
    auc = max(auc, 1 - auc)
    if auc > 0.98:
        bad.append((col, round(float(auc), 4)))
print("Suspicious features:", bad or "none")
sys.exit(1 if bad else 0)
