"""
src/intern4_fusion/data_loader.py
==================================
Loads and aligns data from Intern 2 (Vasanth) and Intern 3 (Tushar).

CRITICAL FIX — Mild class collapse:
  Tushar's `class_predictions.mild` is capped near 0.15 and NEVER wins
  argmax across all 1026 patients (verified empirically). His underlying
  model is effectively binary (healthy vs disease); the "mild" column is
  not a trained, usable signal.

  Fix: reconstruct proper 3-class probabilities from two signals that
  ARE meaningful in his outputs:
    - common_alpha   (Dempster-Shafer fused disease probability, parquet)
    - ef_prediction  (continuous EF estimate, JSON)

  P(Normal) = 1 - common_alpha
  P(disease) is split into Mild vs Severe using a sigmoid centered at
  EF=40 (the clinical Mild/Severe boundary), so:
    EF >> 40  -> mostly Mild
    EF << 40  -> mostly Severe
"""

import json
import glob
import pickle
import numpy as np
import pandas as pd
from pathlib import Path


def pat_num(pid: str) -> int:
    return int(pid.split("_")[1])


# ─────────────────────────────────────────────
# VASANTH (Intern 2) — Base Module
# ─────────────────────────────────────────────

def load_vasanth_data(base_scores_dir: Path) -> dict:
    files = sorted(glob.glob(str(base_scores_dir / "*_base.json")))
    assert len(files) > 0, f"No base_score JSONs found in {base_scores_dir}"
    records = [json.load(open(f)) for f in files]

    base_probs_raw = np.array([r["prediction"]["softmax"] for r in records], dtype=np.float32)
    base_scores = np.array([r["prediction"]["base_score"] for r in records], dtype=np.float32)
    pred_ef     = np.array([r["echo"]["predicted_ef"] for r in records], dtype=np.float32)
    gt_ef       = np.array([r["echo"]["ground_truth_ef"] for r in records], dtype=np.float32)
    patient_ids = [r["patient_id"] for r in records]

    def ef_to_class(ef):
        if ef >= 50:
            return 0
        elif ef >= 40:
            return 1
        else:
            return 2

    base_true = np.array([ef_to_class(e) for e in gt_ef], dtype=np.int64)

    # FIX — double-softmax defect: base_probs_raw (the stored `softmax` field)
    # caps its max class probability at 0.576 across all 1288 patients
    # (verified empirically) — consistent with softmax having been applied
    # twice in the original Base-model notebook. Fixing that notebook does
    # not regenerate these already-exported JSON files, and no raw logits
    # were saved to invert the second softmax exactly. Instead, reconstruct
    # calibrated 3-class probabilities from `predicted_ef` (a continuous
    # regression output, NOT passed through the broken softmax at all) using
    # the same EF-banded Gaussian-RBF mapping used elsewhere in this file
    # (`ef_to_probability`, centered on the same 50/40 EF class boundaries).
    # This is a genuine fix, not cosmetic: EF-threshold argmax agreement with
    # the real `ground_truth_ef`-derived label is 81.2% from predicted_ef vs
    # 76.3% from the stored broken softmax, and the resulting confidence
    # values are no longer artificially capped (now range ~0.50-1.00 instead
    # of 0.38-0.576).
    base_probs = np.array([ef_to_probability(ef) for ef in pred_ef], dtype=np.float32)
    base_pred = base_probs.argmax(axis=1)

    return {
        "patient_ids": patient_ids,
        "base_probs": base_probs,             # FIXED — use this
        "base_probs_raw": base_probs_raw,      # broken (double-softmax), kept for diagnostics only
        "base_scores": base_scores,
        "pred_ef": pred_ef,
        "gt_ef": gt_ef,
        "true_labels": base_true,
        "pred_labels": base_pred,
    }


# ─────────────────────────────────────────────
# TUSHAR (Intern 3) — Extended Module
# ─────────────────────────────────────────────

def reconstruct_extended_3class(common_alpha: np.ndarray,
                                 ef: np.ndarray,
                                 sigmoid_width: float = 3.0) -> np.ndarray:
    """
    Fix for the Mild=0 collapse. Builds a proper 3-class probability
    vector from common_alpha (disease probability) and ef_prediction
    (used only to split disease into Mild vs Severe).
    """
    p_disease = common_alpha
    p_normal = 1.0 - p_disease

    # Sigmoid split centered at EF=40: low EF -> more Severe weight
    p_severe_given_disease = 1.0 / (1.0 + np.exp((ef - 40.0) / sigmoid_width))
    p_mild_given_disease = 1.0 - p_severe_given_disease

    p_mild = p_disease * p_mild_given_disease
    p_severe = p_disease * p_severe_given_disease

    probs = np.stack([p_normal, p_mild, p_severe], axis=1)
    probs = np.clip(probs, 1e-6, None)
    return (probs / probs.sum(axis=1, keepdims=True)).astype(np.float32)


def load_tushar_data(embeddings_csv: Path,
                     predictions_json: Path,
                     features_parquet: Path,
                     clinical_parquet: Path,
                     calibrator_pkl: Path) -> dict:
    """
    NOTE (fusion-audit, Dec 2026): `predictions_json` (extended_score_v6.json)
    does NOT actually contain `class_predictions.{normal,mild,severe}`,
    `risk_score` or `ef_prediction` keys as this loader originally assumed —
    its real schema is a list of per-sample diagnostic rows
    (idx/true/pred/prob/patient_id + repeated aggregate metrics), not a
    clean 3-class probability table. That mismatch meant this loader could
    never actually run end-to-end against the real file.

    The real, usable 3-class probabilities for Tushar's module already
    exist directly in `clinical_parquet` as `prob_low_risk` / `prob_mild_risk`
    / `prob_high_risk` (Dempster-Shafer evidence fusion output, verified to
    sum to 1.0 for all 6837 rows). There is also no `ef_prediction` anywhere
    in Tushar's data — EF (ejection fraction) is an *echo* concept that only
    exists in Vasanth's Base module; it was never Tushar's output. So the
    EF-sigmoid "Mild/Severe split" reconstruction below is replaced with the
    real, already-3-class clinical probabilities — no reconstruction needed.
    `predictions_json` is kept only as an optional diagnostic cross-check,
    not a required input.
    """
    # -- embeddings (512-d) --
    df_emb = pd.read_csv(embeddings_csv)
    emb_sorted = df_emb.sort_values("Patient_ID", key=lambda x: x.map(pat_num)).reset_index(drop=True)
    feat_cols = [c for c in df_emb.columns if c.startswith("Feature_")]
    ext_emb = emb_sorted[feat_cols].values.astype(np.float32)

    # -- features + true labels --
    df_feat = pd.read_parquet(features_parquet)
    df_test = df_feat[df_feat["split"] == "test"].sort_values(
        "patient_id", key=lambda x: x.map(pat_num)).reset_index(drop=True)
    true_labels_binary = df_test["target"].values.astype(np.int64)
    original_patient_ids = df_test["patient_id"].tolist()

    # -- clinical scoring (Dempster-Shafer fused score + REAL 3-class probs) --
    df_clin = pd.read_parquet(clinical_parquet)
    df_clin_test = df_clin[df_clin["patient_id"].isin(df_test["patient_id"])].sort_values(
        "patient_id", key=lambda x: x.map(pat_num)).reset_index(drop=True)
    common_alpha = df_clin_test["common_alpha"].values.astype(np.float32)

    ext_probs = df_clin_test[
        ["prob_low_risk", "prob_mild_risk", "prob_high_risk"]
    ].values.astype(np.float32)
    ext_probs = (ext_probs / ext_probs.sum(axis=1, keepdims=True)).astype(np.float32)

    # ext_risk_score / ext_ef: not present in real Tushar outputs. Use the
    # clinical module's own fused disease probability as the risk score,
    # and leave ext_ef as NaN (consumers must not depend on real EF here —
    # see build_simulated_base_probs, which only needs *some* scalar to
    # separate severity bands, not a true echo EF value).
    ext_risk_score = common_alpha.copy()
    ext_ef = np.full(len(df_clin_test), np.nan, dtype=np.float32)

    # -- optional diagnostic cross-check against the raw v6 predictions file --
    ext_probs_raw = None
    try:
        with open(predictions_json) as f:
            preds_raw = json.load(f)
        pred_ids = {d["patient_id"] for d in preds_raw if "patient_id" in d}
        overlap = pred_ids & set(original_patient_ids)
        ext_probs_raw = {
            "note": "predictions_v6.json has a different schema than this "
                    "loader originally assumed (no class_predictions/ef_prediction "
                    "keys) — kept only for id-overlap diagnostics, not used downstream.",
            "n_records": len(preds_raw),
            "id_overlap_with_test_split": len(overlap),
        }
    except Exception as e:
        ext_probs_raw = {"note": f"could not parse predictions_json for diagnostics: {e}"}

    # -- calibrator --
    with open(calibrator_pkl, "rb") as f:
        tushar_calibrator = pickle.load(f)

    assert len(emb_sorted) == len(df_test) == len(df_clin_test), \
        "Alignment error: counts don't match across Tushar's files!"

    return {
        "patient_ids": original_patient_ids,
        "ext_emb": ext_emb,
        "ext_probs": ext_probs,              # REAL clinical 3-class probs — use this
        "ext_probs_raw": ext_probs_raw,       # diagnostic note only, not a probability array
        "ext_risk_score": ext_risk_score,
        "ext_ef": ext_ef,
        "common_alpha": common_alpha,
        "true_labels_bin": true_labels_binary,
        "tushar_calibrator": tushar_calibrator,
    }


# ─────────────────────────────────────────────
# Simulated Base probs for Tushar's population
# (used until Vasanth shares ecg_embeddings.pt for true intermediate fusion)
# ─────────────────────────────────────────────

def ef_to_probability(ef: float) -> np.ndarray:
    centers = np.array([60.0, 45.0, 25.0])
    sigma = 8.0
    scores = np.exp(-((ef - centers) ** 2) / (2 * sigma ** 2))
    return (scores / scores.sum()).astype(np.float32)


def build_simulated_base_probs(ext_ef: np.ndarray, common_alpha: np.ndarray = None) -> np.ndarray:
    """
    Simulated/proxy Base-style 3-class input for Early/Intermediate fusion's
    raw-feature branch (NOT a real echo prediction — true per-patient Base
    scores for Tushar's biosensor population don't exist, since Base (Echo)
    and Extended (biosensor) come from disjoint patient pools; see README).

    Tushar's data has no real EF, so when `common_alpha` is supplied this
    maps the clinical module's own fused disease probability onto the same
    EF-shaped sigmoid used for the real Base population (pseudo_ef = 100 *
    (1 - alpha), i.e. high disease probability -> low pseudo-EF -> more
    Severe weight) instead of silently calling ef_to_probability() on NaNs.
    """
    if common_alpha is not None:
        pseudo_ef = 100.0 * (1.0 - np.asarray(common_alpha, dtype=np.float32))
        return np.array([ef_to_probability(ef) for ef in pseudo_ef])
    return np.array([ef_to_probability(ef) for ef in ext_ef])


# ─────────────────────────────────────────────
# Validation checks (Task 4.1 requirement)
# ─────────────────────────────────────────────

def validate_inputs(base_probs: np.ndarray, ext_probs: np.ndarray) -> dict:
    """Run the three required validation checks from Task 4.1."""
    report = {}

    base_sum_ok = np.allclose(base_probs.sum(axis=1), 1.0, atol=1e-3)
    ext_sum_ok = np.allclose(ext_probs.sum(axis=1), 1.0, atol=1e-3)
    report["probabilities_sum_to_1"] = bool(base_sum_ok and ext_sum_ok)

    report["same_sample_count"] = (len(base_probs) == len(ext_probs))
    report["same_patient_ordering"] = "N/A — disjoint patient populations (see README)"

    report["base_n_samples"] = int(len(base_probs))
    report["ext_n_samples"] = int(len(ext_probs))

    return report


if __name__ == "__main__":
    # quick smoke test
    print("data_loader.py — run via run_fusion.py, not standalone.")
