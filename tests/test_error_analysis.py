import pytest

from core_engine.ml_engine.error_analysis import group_errors, quantile_groups


def test_group_errors_counts_and_rates():
    groups = ["a", "a", "a", "a", "b", "b"]
    predictions = [1, 0, 1, 0, 1, 1]
    targets = [1, 1, 0, 0, 1, 1]
    a, b = group_errors(groups, predictions, targets)

    assert (a.group, a.count, a.positives) == ("a", 4, 2)
    assert a.error_rate == 0.5
    assert a.false_positive_rate == 0.5
    assert a.false_negative_rate == 0.5

    assert (b.group, b.count, b.error_rate) == ("b", 2, 0.0)
    assert b.false_positive_rate is None  # b grubunda gerçek negatif yok
    assert b.false_negative_rate == 0.0


def test_group_errors_rejects_bad_input():
    with pytest.raises(ValueError):
        group_errors(["a"], [1, 0], [1, 0])
    with pytest.raises(ValueError):
        group_errors(["a"], [2], [1])
    with pytest.raises(ValueError):
        group_errors([], [], [])


def test_quantile_groups():
    assert quantile_groups([4, 1, 3, 2], quantiles=4) == [3, 0, 2, 1]
    assert quantile_groups([5, 5, 5, 5], quantiles=4) == [3, 3, 3, 3]
    assert set(quantile_groups(list(range(100)), quantiles=4)) == {0, 1, 2, 3}
    with pytest.raises(ValueError):
        quantile_groups([], quantiles=4)
