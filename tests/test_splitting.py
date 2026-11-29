"""Kayıt tabanlı veri ayrımı testleri."""

from collections import Counter

import pytest

from core_engine.data_pipeline.splitting import RecordSplitter, SplitConfig


def test_assignment_does_not_depend_on_input_order() -> None:
    """Kayıt sırası değişse de atamalar değişmemeli."""
    splitter = RecordSplitter()

    forward = {i: splitter.assign(i) for i in range(100)}
    backward = {i: splitter.assign(i) for i in reversed(range(100))}

    assert forward == backward


def test_independent_instances_produce_same_assignments() -> None:
    """Aynı ayarlar farklı nesnelerde aynı sonucu vermeli."""
    first = RecordSplitter(SplitConfig(seed=7))
    second = RecordSplitter(SplitConfig(seed=7))

    assert [first.assign(i) for i in range(100)] == [
        second.assign(i) for i in range(100)
    ]


def test_new_records_do_not_change_existing_assignments() -> None:
    """Veri kümesine yeni kayıt eklenince eski ayrım korunmalı."""
    splitter = RecordSplitter()

    original = {i: splitter.assign(i) for i in range(100)}
    extended = {i: splitter.assign(i) for i in range(200)}

    assert all(extended[i] == split for i, split in original.items())


def test_splits_are_disjoint_and_cover_all_records() -> None:
    """Her kayıt tam bir bölümde bulunmalı."""
    splitter = RecordSplitter()
    groups: dict[str, set[int]] = {
        "train": set(),
        "validation": set(),
        "test": set(),
    }

    for record_id in range(1000):
        groups[splitter.assign(record_id)].add(record_id)

    assert groups["train"].isdisjoint(groups["validation"])
    assert groups["train"].isdisjoint(groups["test"])
    assert groups["validation"].isdisjoint(groups["test"])
    assert set.union(*groups.values()) == set(range(1000))


def test_proportions_are_reasonable_for_large_sample() -> None:
    """Sabit bir büyük örneklemde oranlar hedeflere yakın olmalı."""
    splitter = RecordSplitter()
    total = 20_000
    counts = Counter(splitter.assign(i) for i in range(total))

    assert abs(counts["train"] / total - 0.70) < 0.02
    assert abs(counts["validation"] / total - 0.15) < 0.02
    assert abs(counts["test"] / total - 0.15) < 0.02


@pytest.mark.parametrize(
    "settings",
    [
        {"train_ratio": 0.80},
        {"validation_ratio": 0.0},
        {"test_ratio": float("nan")},
        {"seed": -1},
    ],
)
def test_invalid_configuration_is_rejected(
    settings: dict[str, float | int],
) -> None:
    with pytest.raises(ValueError):
        SplitConfig(**settings)


def test_negative_record_id_is_rejected() -> None:
    with pytest.raises(ValueError):
        RecordSplitter().assign(-1)