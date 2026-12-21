"""Regression tests for the calibration diagnostics."""

from __future__ import annotations

import math

import numpy as np

from bitig.metrics.calibration import brier_score, expected_calibration_error


def test_ece_is_nan_for_nan_probabilities() -> None:
    proba = np.array([[np.nan, np.nan], [0.9, 0.1]])
    assert math.isnan(expected_calibration_error(np.array(["a", "b"]), proba))


def test_brier_maximum_is_two_for_any_number_of_classes() -> None:
    proba = np.eye(5)[[0]]
    assert brier_score(np.array(["b"]), proba, classes=np.array(list("abcde"))) == 2.0
