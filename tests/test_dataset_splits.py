"""Veri ayrımının PyTorch okuyucusuna entegrasyon testleri."""

from pathlib import Path

import pytest
from torch.utils.data import DataLoader

from core_engine.data_pipeline.dataset import SyntheticParquetDataset
from core_engine.data_pipeline.parquet_builder import (
    BuilderConfig,
    build_parquet,
)
from core_engine.data_pipeline.splitting import (
    RecordSplitter,
    SplitConfig,
    SplitName,
)


def read_ids(
    path: Path,
    split: SplitName,
    config: SplitConfig,
    batch_size: int,
    workers: int = 0,
) -> list[int]:
    """Seçilen bölümdeki bütün kayıt kimliklerini oku."""
    dataset = SyntheticParquetDataset(
        path,
        batch_size=batch_size,
        split=split,
        split_config=config,
    )
    loader = DataLoader(dataset, batch_size=None, num_workers=workers)

    ids: list[int] = []
    for batch in loader:
        assert batch["target"].numel() > 0
        ids.extend(batch["record_id"].tolist())

    return ids


def test_sections_match_splitter_and_cover_dataset(tmp_path: Path) -> None:
    """Özel ayarlarda bölümler doğru, ayrık ve eksiksiz olmalı."""
    path = tmp_path / "data.parquet"
    build_parquet(BuilderConfig(path, rows=101, batch_size=20))

    config = SplitConfig(
        train_ratio=0.60,
        validation_ratio=0.20,
        test_ratio=0.20,
        seed=17,
    )
    splitter = RecordSplitter(config)
    groups: dict[str, set[int]] = {}

    for name in ("train", "validation", "test"):
        ids = read_ids(path, name, config, batch_size=13)
        expected = {
            record_id
            for record_id in range(101)
            if splitter.assign(record_id) == name
        }

        assert len(ids) == len(set(ids))
        assert set(ids) == expected
        groups[name] = set(ids)

    assert groups["train"].isdisjoint(groups["validation"])
    assert groups["train"].isdisjoint(groups["test"])
    assert groups["validation"].isdisjoint(groups["test"])
    assert set.union(*groups.values()) == set(range(101))


@pytest.mark.parametrize("workers", [0, 2])
def test_membership_is_independent_of_batch_and_workers(
    tmp_path: Path,
    workers: int,
) -> None:
    """Batch ve worker değişince eğitim kayıtları değişmemeli."""
    path = tmp_path / "data.parquet"
    build_parquet(BuilderConfig(path, rows=101, batch_size=20))
    config = SplitConfig()

    reference = read_ids(path, "train", config, batch_size=7)
    actual = read_ids(
        path,
        "train",
        config,
        batch_size=19,
        workers=workers,
    )

    assert len(actual) == len(set(actual))
    assert sorted(actual) == sorted(reference)


def test_invalid_split_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="split"):
        SyntheticParquetDataset(
            tmp_path / "unused.parquet",
            split="unknown",
        )