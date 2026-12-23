"""Regression test for src/ecg/detect_peaks_100.py -- pins the R-peak detector's
accuracy against MIT-BIH record 100's real beat annotations so a future change
to the filter chain or peak-finding parameters can't silently regress detection
quality without a test failing."""
import os

import pytest

wfdb = pytest.importorskip("wfdb")

from src.ecg.detect_peaks_100 import (  # noqa: E402
    beat_features,
    clean_signal,
    detect_r_peaks,
    load_full_signal,
    validate_against_annotations,
)


@pytest.fixture(scope="module")
def pipeline_result():
    if not os.path.exists("src/ecg/data/mit-bih/raw/100.dat"):
        pytest.skip("MIT-BIH record 100 not present in this checkout")
    sig_raw, ann = load_full_signal()
    sig_clean = clean_signal(sig_raw)
    peaks, _ = detect_r_peaks(sig_clean)
    return peaks, ann


def test_detects_a_physiologically_plausible_number_of_beats(pipeline_result):
    peaks, ann = pipeline_result
    # ~30 minute record at a resting heart rate should give roughly 1,500-3,500 beats
    assert 1500 <= len(peaks) <= 3500


def test_accuracy_against_ground_truth_annotations(pipeline_result):
    peaks, ann = pipeline_result
    acc = validate_against_annotations(peaks, ann)
    # Pin to a conservative floor below the observed ~0.9996 so minor, non-regressive
    # changes to the filter chain don't break CI, while a real regression would.
    assert acc["precision"] >= 0.98
    assert acc["recall"] >= 0.98
    assert acc["f1"] >= 0.98


def test_beat_features_are_physiologically_sane(pipeline_result):
    peaks, _ = pipeline_result
    feats = beat_features(peaks)
    assert 30 <= feats["mean_hr_bpm"] <= 220
    assert feats["rmssd_ms"] is not None and feats["rmssd_ms"] >= 0
    assert feats["sdnn_ms"] is not None and feats["sdnn_ms"] >= 0
