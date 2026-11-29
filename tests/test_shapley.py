"""Tam Shapley hesabının matematiksel garantilerini doğrulayan testler."""

import numpy as np
import pytest

from core_engine.ml_engine.shapley import exact_shapley

RNG = np.random.default_rng(0)
BACKGROUND = RNG.normal(size=(50, 3))


def test_linear_model_has_known_answer() -> None:
    """Doğrusal modelde katkı = ağırlık * (değer - arka plan ortalaması)."""
    weights = np.array([2.0, -1.0, 0.5])
    record = np.array([1.0, 2.0, 3.0])

    contributions, base = exact_shapley(lambda rows: rows @ weights, record, BACKGROUND)

    expected = weights * (record - BACKGROUND.mean(axis=0))
    np.testing.assert_allclose(contributions, expected)
    assert base == pytest.approx(float((BACKGROUND @ weights).mean()))


def test_contributions_sum_to_prediction_minus_base() -> None:
    """Verimlilik: katkıların toplamı tahmin ile taban farkına eşit olmalı."""

    def model(rows: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-(rows[:, 0] * rows[:, 1] + np.sin(rows[:, 2]))))

    record = np.array([0.5, -2.0, 1.0])
    contributions, base = exact_shapley(model, record, BACKGROUND)

    assert contributions.sum() == pytest.approx(
        float(model(record[None, :])[0]) - base
    )


def test_unused_feature_gets_zero() -> None:
    """Modelin hiç bakmadığı özelliğin katkısı sıfır olmalı."""
    contributions, _ = exact_shapley(
        lambda rows: rows[:, 0] ** 2 + rows[:, 1],
        np.array([3.0, 1.0, 100.0]),
        BACKGROUND,
    )

    assert contributions[2] == pytest.approx(0.0)


def test_symmetric_features_get_equal_share() -> None:
    """Modelde aynı rolü oynayan özellikler eşit katkı almalı."""
    background = np.zeros((1, 3))
    contributions, _ = exact_shapley(
        lambda rows: rows[:, 0] * rows[:, 1],
        np.array([2.0, 2.0, 0.0]),
        background,
    )

    assert contributions[0] == pytest.approx(contributions[1])
    assert contributions[0] == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("record", "background"),
    [
        (np.array([]), np.zeros((1, 0))),
        (np.array([1.0, 2.0]), np.zeros((5, 3))),
        (np.array([1.0, np.nan, 0.0]), np.zeros((5, 3))),
        (np.zeros(11), np.zeros((5, 11))),
        (np.zeros(3), np.zeros((0, 3))),
    ],
)
def test_invalid_inputs_are_rejected(record: np.ndarray, background: np.ndarray) -> None:
    with pytest.raises(ValueError):
        exact_shapley(lambda rows: rows.sum(axis=1), record, background)


def test_bad_model_output_is_rejected() -> None:
    with pytest.raises(ValueError, match="çıktı"):
        exact_shapley(lambda rows: np.zeros((len(rows), 2)), np.zeros(3), BACKGROUND)
