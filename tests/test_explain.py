"""Tablo açıklama sarmalayıcısının testleri."""

import numpy as np
import pytest

from core_engine.ml_engine.explain import explain_tabular

NAMES = ["feature_1", "feature_2"]


class LinearProbabilityModel:
    """Bilinen cevabı olan, olasılık döndüren basit model."""

    def predict_proba(self, numerical, categorical, feature_names):
        assert list(feature_names) == NAMES
        assert categorical.dtype == np.int64
        assert categorical.shape == (len(numerical), 1)
        return 0.5 + 0.1 * numerical[:, 0] - 0.05 * numerical[:, 1] + 0.02 * categorical[:, 0]


def test_contributions_match_known_linear_answer() -> None:
    bg_numerical = np.array([[0.0, 0.0], [1.0, 2.0]])
    bg_categories = np.array([0, 2])

    result = explain_tabular(
        LinearProbabilityModel(),
        NAMES,
        "category_id",
        np.array([2.0, 1.0]),
        3,
        bg_numerical,
        bg_categories,
    )

    assert result.contributions["feature_1"] == pytest.approx(0.1 * (2.0 - 0.5))
    assert result.contributions["feature_2"] == pytest.approx(-0.05 * (1.0 - 1.0))
    assert result.contributions["category_id"] == pytest.approx(0.02 * (3 - 1))
    assert sum(result.contributions.values()) == pytest.approx(
        result.prediction - result.base_value
    )


def test_float_category_is_rejected() -> None:
    with pytest.raises(TypeError):
        explain_tabular(
            LinearProbabilityModel(),
            NAMES,
            "category_id",
            np.array([0.0, 0.0]),
            1.5,
            np.zeros((2, 2)),
            np.array([0, 1]),
        )


def test_mismatched_shapes_are_rejected() -> None:
    with pytest.raises(ValueError):
        explain_tabular(
            LinearProbabilityModel(),
            NAMES,
            "category_id",
            np.array([0.0]),
            1,
            np.zeros((2, 2)),
            np.array([0, 1]),
        )
