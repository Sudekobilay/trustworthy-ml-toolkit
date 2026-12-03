"""Compare post-hoc calibration methods for binary logits.

Methods (all fitted on VALIDATION logits, evaluated on TEST):

* ``uncalibrated``: ``sigmoid(logit)``.
* ``temperature_scaling``: the existing :class:`TemperatureScaler` (served).
* ``platt``: ``sigmoid(a * logit + b)`` via (nearly unregularized) logistic
  regression on the logit.
* ``isotonic``: monotone, piecewise-constant map of ``sigmoid(logit)``.

This module is for analysis only; it does not change the served calibration
bundle (which remains temperature scaling).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from core_engine.ml_engine.calibration import (
    TemperatureScaler,
    _sigmoid,
    _validate_logits,
    _validate_targets,
    brier_score,
    expected_calibration_error,
)

METHODS = ("uncalibrated", "temperature_scaling", "platt", "isotonic")
_EPS = 1e-12

Calibrator = Callable[[NDArray[np.float64]], NDArray[np.float64]]


def log_loss(probabilities: NDArray, targets: NDArray, eps: float = _EPS) -> float:
    """Mean binary cross-entropy; probabilities clipped to [eps, 1-eps]."""
    probs = np.clip(np.asarray(probabilities, dtype=np.float64), eps, 1.0 - eps)
    labels = _validate_targets(targets, probs.size)
    return float(-np.mean(labels * np.log(probs) + (1 - labels) * np.log(1 - probs)))


def calibration_metrics(
    probabilities: NDArray, targets: NDArray, bins: int = 10
) -> dict[str, float]:
    probs = np.asarray(probabilities, dtype=np.float64)
    return {
        "ece": expected_calibration_error(probs, targets, bins=bins),
        "brier": brier_score(probs, targets),
        "log_loss": log_loss(probs, targets),
    }


def fit_calibrators(
    logits: NDArray, targets: NDArray
) -> dict[str, tuple[Calibrator, dict[str, object]]]:
    """Fit every method; returns ``name -> (predict_fn, params)``."""
    values = _validate_logits(logits)
    labels = _validate_targets(targets, values.size)
    if labels.min() == labels.max():
        raise ValueError("Calibration data must contain both classes.")

    scaler = TemperatureScaler.fit(values, labels)

    platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    platt.fit(values.reshape(-1, 1), labels.astype(np.int64))
    slope = float(platt.coef_[0, 0])
    intercept = float(platt.intercept_[0])

    isotonic = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    isotonic.fit(_sigmoid(values), labels)

    def uncalibrated(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _sigmoid(_validate_logits(x))

    def platt_fn(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return _sigmoid(slope * _validate_logits(x) + intercept)

    def isotonic_fn(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(
            isotonic.predict(_sigmoid(_validate_logits(x))), dtype=np.float64
        )

    return {
        "uncalibrated": (uncalibrated, {}),
        "temperature_scaling": (
            scaler.predict_proba,
            {"temperature": scaler.temperature},
        ),
        "platt": (platt_fn, {"slope": slope, "intercept": intercept}),
        "isotonic": (
            isotonic_fn,
            {"breakpoints": int(len(isotonic.X_thresholds_))},
        ),
    }


def compare_calibration_methods(
    validation_logits: NDArray,
    validation_targets: NDArray,
    test_logits: NDArray,
    test_targets: NDArray,
    bins: int = 10,
) -> dict[str, object]:
    """Fit on validation, report ECE/Brier/log-loss on validation and test."""
    test_values = _validate_logits(test_logits)
    test_labels = _validate_targets(test_targets, test_values.size)
    val_values = _validate_logits(validation_logits)
    val_labels = _validate_targets(validation_targets, val_values.size)
    fitted = fit_calibrators(val_values, val_labels)
    methods: dict[str, object] = {}
    for name in METHODS:
        predict, params = fitted[name]
        methods[name] = {
            "params": params,
            "validation": calibration_metrics(predict(val_values), val_labels, bins),
            "test": calibration_metrics(predict(test_values), test_labels, bins),
        }
    best = min(METHODS, key=lambda n: methods[n]["test"]["ece"])  # type: ignore[index]
    return {
        "fit_split": "validation",
        "eval_split": "test",
        "bins": bins,
        "validation_count": int(val_values.size),
        "test_count": int(test_values.size),
        "methods": methods,
        "best_test_ece": best,
    }
