import pytest

from core_engine.ml_engine.ranking_metrics import (
    average_precision,
    reliability_table,
    roc_auc,
)


def test_roc_auc_perfect_and_reversed():
    assert roc_auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert roc_auc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0


def test_roc_auc_known_value_with_ties():
    # sklearn.metrics.roc_auc_score ile aynı sonuç: 0.75
    assert roc_auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx(0.75)
    assert roc_auc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == pytest.approx(0.5)


def test_average_precision_known_value():
    # sklearn.metrics.average_precision_score ile aynı sonuç: 0.8333...
    assert average_precision([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx(
        5 / 6
    )


def test_single_class_rejected():
    with pytest.raises(ValueError):
        roc_auc([0.1, 0.2], [1, 1])
    with pytest.raises(ValueError):
        average_precision([0.1, 0.2], [0, 0])


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        roc_auc([0.1], [0, 1])
    with pytest.raises(ValueError):
        roc_auc([1.5, 0.1], [0, 1])
    with pytest.raises(ValueError):
        roc_auc([0.5, 0.1], [2, 0])


def test_reliability_table_bins():
    table = reliability_table([0.05, 0.15, 0.95, 1.0], [0, 0, 1, 0], bins=10)
    assert [b.count for b in table] == [1, 1, 2]
    assert table[-1].positive_rate == 0.5
    assert table[-1].mean_probability == pytest.approx(0.975)
    assert sum(b.count for b in table) == 4
