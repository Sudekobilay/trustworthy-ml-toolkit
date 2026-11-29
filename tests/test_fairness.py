import pytest

from core_engine.ml_engine.fairness import fairness_report


def test_identical_groups_have_zero_gaps():
    groups = ["a"] * 4 + ["b"] * 4
    predictions = [1, 0, 1, 0] * 2
    targets = [1, 0, 0, 1] * 2
    report = fairness_report(groups, predictions, targets, min_group_size=1)
    assert report.demographic_parity_gap == 0.0
    assert report.false_positive_rate_gap == 0.0
    assert report.false_negative_rate_gap == 0.0
    assert report.equalized_odds_gap == 0.0


def test_gaps_between_groups():
    # a: FPR 0, FNR 0, seçilme 0.5 | b: FPR 1, FNR 0.5, seçilme 0.75
    groups = ["a"] * 4 + ["b"] * 4
    predictions = [1, 1, 0, 0, 1, 0, 1, 1]
    targets = [1, 1, 0, 0, 1, 1, 0, 0]
    report = fairness_report(groups, predictions, targets, min_group_size=1)
    assert report.selection_rates == {"a": 0.5, "b": 0.75}
    assert report.demographic_parity_gap == pytest.approx(0.25)
    assert report.false_positive_rate_gap == pytest.approx(1.0)
    assert report.false_negative_rate_gap == pytest.approx(0.5)
    assert report.equalized_odds_gap == pytest.approx(1.0)


def test_small_groups_are_excluded_from_gaps():
    groups = ["a"] * 4 + ["b"] * 4 + ["c"]
    predictions = [1, 0, 1, 0] * 2 + [1]
    targets = [1, 0, 0, 1] * 2 + [0]
    report = fairness_report(groups, predictions, targets, min_group_size=2)
    assert report.excluded_groups == ["c"]
    assert report.false_positive_rate_gap == 0.0


def test_needs_two_comparable_groups():
    with pytest.raises(ValueError):
        fairness_report(["a", "a"], [1, 0], [1, 0], min_group_size=1)
    with pytest.raises(ValueError):
        fairness_report(["a", "b"], [1, 0], [1, 0], min_group_size=2)
