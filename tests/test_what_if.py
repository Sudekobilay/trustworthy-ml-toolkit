import numpy as np
import pytest

from core_engine.ml_engine.what_if import what_if

NAMES = ["feature_1", "feature_2"]


def linear_predict(numerical, categorical):
    # Basit, elle doğrulanabilir sahte model.
    return 0.1 * numerical[:, 0] + 0.01 * categorical[:, 0]


def test_numerical_sweep_keeps_other_features_fixed():
    calls = []

    def predict(numerical, categorical):
        calls.append((numerical.copy(), categorical.copy()))
        return linear_predict(numerical, categorical)

    result = what_if(
        predict, [1.0, 5.0], 2, NAMES, "category_id", "feature_1", [2.0, 3.0]
    )
    assert result.original_value == 1.0
    assert result.original_probability == pytest.approx(0.12)
    assert [p.probability for p in result.points] == pytest.approx([0.22, 0.32])
    assert [p.change for p in result.points] == pytest.approx([0.1, 0.2])
    numerical, categorical = calls[0]
    assert len(calls) == 1  # tek toplu çağrı
    np.testing.assert_array_equal(numerical[:, 1], [5.0, 5.0, 5.0])
    np.testing.assert_array_equal(categorical[:, 0], [2, 2, 2])


def test_category_sweep():
    result = what_if(
        linear_predict, [1.0, 0.0], 0, NAMES, "category_id", "category_id", [1, 3]
    )
    assert result.original_value == 0.0
    assert [p.change for p in result.points] == pytest.approx([0.01, 0.03])


@pytest.mark.parametrize(
    ("feature", "values"),
    [
        ("unknown", [1.0]),
        ("feature_1", []),
        ("feature_1", [float("nan")]),
        ("category_id", [1.5]),
    ],
)
def test_invalid_requests(feature, values):
    with pytest.raises(ValueError):
        what_if(linear_predict, [1.0, 0.0], 0, NAMES, "category_id", feature, values)
