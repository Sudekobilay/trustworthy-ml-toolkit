"""Sıcaklık ölçekleme ve kalibrasyon ölçütlerinin testleri."""

from pathlib import Path

import numpy as np
import pytest

from core_engine.ml_engine.calibration import (
    TemperatureScaler,
    brier_score,
    expected_calibration_error,
)


def overconfident_data(
    seed: int = 0, size: int = 20_000, inflation: float = 3.0
) -> tuple[np.ndarray, np.ndarray]:
    """Gerçek olasılığı bilinen veri üret; model logit'lerini şişir."""
    rng = np.random.default_rng(seed)
    true_logits = rng.normal(0.0, 1.5, size)
    targets = (rng.random(size) < 1 / (1 + np.exp(-true_logits))).astype(float)
    return true_logits * inflation, targets


def test_overconfident_model_gets_temperature_near_inflation() -> None:
    logits, targets = overconfident_data()

    scaler = TemperatureScaler.fit(logits, targets)

    assert scaler.temperature == pytest.approx(3.0, rel=0.1)
    assert scaler.calibration_samples == logits.size


def test_calibration_improves_metrics_on_new_data() -> None:
    """T validation'da öğrenilir, ayrı veride değerlendirilir."""
    fit_logits, fit_targets = overconfident_data(seed=1)
    new_logits, new_targets = overconfident_data(seed=2)
    scaler = TemperatureScaler.fit(fit_logits, fit_targets)

    raw = 1 / (1 + np.exp(-new_logits))
    calibrated = scaler.predict_proba(new_logits)

    assert expected_calibration_error(calibrated, new_targets) < (
        expected_calibration_error(raw, new_targets) / 2
    )
    assert brier_score(calibrated, new_targets) < brier_score(raw, new_targets)


def test_class_decisions_are_unchanged() -> None:
    """Pozitif T logit işaretini korur; 0.5 kararları değişmez."""
    logits, targets = overconfident_data(seed=3)
    scaler = TemperatureScaler.fit(logits, targets)

    calibrated = scaler.predict_proba(logits)

    np.testing.assert_array_equal(calibrated >= 0.5, logits >= 0)


def test_extreme_logits_stay_finite() -> None:
    scaler = TemperatureScaler(temperature=0.5, calibration_samples=10)

    result = scaler.predict_proba(np.array([-1000.0, 0.0, 1000.0]))

    assert np.isfinite(result).all()
    np.testing.assert_allclose(result, [0.0, 0.5, 1.0])


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "calibration.json"
    original = TemperatureScaler(temperature=1.7, calibration_samples=500)

    original.save(path)

    assert TemperatureScaler.load(path) == original


@pytest.mark.parametrize(
    ("logits", "targets"),
    [
        ([], []),
        ([1.0, np.nan], [0, 1]),
        ([1.0, 2.0], [0]),
        ([1.0, 2.0], [0, 2]),
        ([1.0, 2.0], [1, 1]),
    ],
)
def test_invalid_fit_inputs_are_rejected(logits: list, targets: list) -> None:
    with pytest.raises(ValueError):
        TemperatureScaler.fit(np.array(logits), np.array(targets))


@pytest.mark.parametrize("temperature", [0.0, -1.0, float("inf"), 1])
def test_invalid_temperature_is_rejected(temperature: float) -> None:
    with pytest.raises(ValueError):
        TemperatureScaler(temperature=temperature, calibration_samples=10)


def test_perfect_predictions_have_zero_errors() -> None:
    probabilities = np.array([0.0, 1.0, 0.0, 1.0])
    targets = np.array([0, 1, 0, 1])

    assert brier_score(probabilities, targets) == 0.0
    assert expected_calibration_error(probabilities, targets) == 0.0
