"""Drift (PSI) olcumlerinin testleri."""

import math

import numpy as np
import pytest

from core_engine.ml_engine.drift import flag_rate_change, psi, psi_level


def test_identical_data_has_near_zero_psi() -> None:
    data = np.random.default_rng(0).normal(size=2000)
    assert psi(data, data) == pytest.approx(0.0, abs=1e-9)


def test_shifted_distribution_is_detected() -> None:
    rng = np.random.default_rng(1)
    value = psi(rng.normal(size=5000), rng.normal(1.0, 1.0, 5000))
    assert psi_level(value) == "drift"


def test_psi_grows_with_shift() -> None:
    rng = np.random.default_rng(2)
    reference = rng.normal(size=5000)
    small = psi(reference, rng.normal(0.2, 1.0, 5000))
    large = psi(reference, rng.normal(0.8, 1.0, 5000))
    assert 0 < small < large


def test_levels_use_documented_limits() -> None:
    assert psi_level(0.05) == "stable"
    assert psi_level(0.1) == "warning"
    assert psi_level(0.25) == "warning"
    assert psi_level(0.26) == "drift"


def test_flag_rate_change() -> None:
    result = flag_rate_change([False, False, False, True], [True, True, False, False])
    assert result["reference_rate"] == 0.25
    assert result["current_rate"] == 0.5
    assert result["difference"] == 0.25


@pytest.mark.parametrize(
    ("reference", "current", "bins"),
    [([], [0.1], 10), ([0.1], [math.nan], 10), ([0.1, 0.2], [0.1], 1)],
)
def test_invalid_input_is_rejected(reference, current, bins) -> None:
    with pytest.raises(ValueError):
        psi(reference, current, bins=bins)


def test_constant_reference_does_not_crash() -> None:
    value = psi([0.5] * 100, [0.5] * 50 + [0.9] * 50)
    assert math.isfinite(value) and value > 0