"""OOD eşik seçiminin testleri."""

import numpy as np
import pytest

from core_engine.security.ood_threshold import QuantileOODThreshold


def test_known_quantile_threshold() -> None:
    scores = np.arange(100, dtype=np.float64)

    policy = QuantileOODThreshold.from_scores(
        scores,
        target_tail_fraction=0.10,
    )

    assert policy.threshold == 90.0
    assert policy.calibration_samples == 100
    assert policy.flag(scores).sum() == 9


def test_equal_scores_are_not_flagged() -> None:
    policy = QuantileOODThreshold.from_scores(np.ones(100))

    np.testing.assert_array_equal(
        policy.flag(np.array([0.5, 1.0, 1.1])),
        [False, False, True],
    )


@pytest.mark.parametrize(
    "scores",
    [
        np.array([]),
        np.array([-1.0]),
        np.array([float("nan")]),
    ],
)
def test_invalid_scores_are_rejected(scores: np.ndarray) -> None:
    with pytest.raises(ValueError):
        QuantileOODThreshold.from_scores(scores)


def test_invalid_tail_fraction_is_rejected() -> None:
    with pytest.raises(ValueError):
        QuantileOODThreshold.from_scores(
            np.array([1.0, 2.0]),
            target_tail_fraction=0.0,
        )