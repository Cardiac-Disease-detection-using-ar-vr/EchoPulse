"""
Regression test for the calibration-lookup-table truncation bug fixed on
2026-12-21: get_calibration_params() used to store only the first 5 isotonic
threshold points plus a literal "..." placeholder, which both broke JSON
Schema validation of unified_score.json and meant the exported file could
not actually be used to reproduce calibrated_probabilities from scratch.
This test pins the fix so it can't silently regress.

Run: pytest tests/test_fusion_calibration.py -v
"""

import numpy as np
import pytest

pytest.importorskip("sklearn")
from sklearn.isotonic import IsotonicRegression

from src.fusion.calibration import get_calibration_params


def _fit_calibrator(n_points=20):
    x = np.linspace(0, 1, n_points)
    y = np.clip(x + np.random.default_rng(0).normal(0, 0.02, n_points), 0, 1)
    cal = IsotonicRegression(out_of_bounds="clip")
    cal.fit(x, y)
    return cal


def test_calibration_params_are_full_not_truncated():
    cal = _fit_calibrator(n_points=30)
    params = get_calibration_params([cal, cal, cal])

    for label in ("normal", "mild", "severe"):
        entry = params[label]
        # The whole point of the fix: no truncation placeholder anywhere.
        assert "..." not in entry["x_thresholds"]
        assert "..." not in entry["y_thresholds"]
        # The arrays must actually match the length they claim.
        assert len(entry["x_thresholds"]) == entry["n_thresholds"]
        assert len(entry["y_thresholds"]) == entry["n_thresholds"]
        # And every value must be a real, JSON-serializable number.
        assert all(isinstance(v, float) for v in entry["x_thresholds"])
        assert all(isinstance(v, float) for v in entry["y_thresholds"])


def test_calibration_params_schema_shape():
    cal = _fit_calibrator(n_points=8)
    params = get_calibration_params([cal, cal, cal])
    assert set(params.keys()) == {"normal", "mild", "severe"}
    for entry in params.values():
        assert entry["method"] == "isotonic_regression"
        assert isinstance(entry["n_thresholds"], int)
