"""SUPERSEDED (2026-12-15) -- do not use. Kept only for history.

Write the VR scene's patient list from the v7 predictions.

Replaced by scripts/build_vr_data_honest.py, which uses a subject-grouped
split (no BIDMC subject crosses train/val/test) and only shows held-out
test-split patients, so every score it writes is a genuine out-of-sample
prediction. This script doesn't do either of those -- running it will
regenerate src/vr/patients.json with the older, less rigorous data. See
src/vr/README.md's "Data source" section for the full explanation.

Usage (from the repository root, if you specifically need the old
behavior for comparison): python scripts/build_vr_data.py
"""
import json
from pathlib import Path

SRC = Path("results/biosensor_lipid/v7/predictions_v7.json")
OUT = Path("src/vr/patients.json")


def main() -> None:
    """Keep 10 patients from each risk band, for an easy-to-demo dropdown."""
    bands: dict[int, list] = {0: [], 1: [], 2: []}
    for row in json.loads(SRC.read_text()):
        score = row["risk_score"]
        band = 0 if score <= 33 else 1 if score <= 66 else 2
        if len(bands[band]) < 10:
            bands[band].append({"id": row["patient_id"], "score": score,
                                "probs": row["class_predictions"], "ef": row["ef_prediction"],
                                "model": row["model_version"]})
    patients = sorted((p for b in bands.values() for p in b), key=lambda p: p["id"])
    OUT.write_text(json.dumps(patients, indent=1))
    print({k: len(v) for k, v in bands.items()})


if __name__ == "__main__":
    main()
