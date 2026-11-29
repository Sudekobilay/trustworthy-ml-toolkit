"""PyTorch veri okuyucusunun davranış testleri."""

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from core_engine.data_pipeline.dataset import SyntheticParquetDataset
from core_engine.data_pipeline.parquet_builder import (
    BuilderConfig,
    build_parquet,
)


@pytest.mark.parametrize("num_workers", [0, 2])
def test_all_records_are_read_once(
    tmp_path: Path,
    num_workers: int,
) -> None:
    """Tek ve çoklu worker'da bütün kayıtlar tam bir kez okunmalı."""
    output = tmp_path / "dataset.parquet"
    build_parquet(BuilderConfig(output, rows=53, batch_size=10))

    dataset = SyntheticParquetDataset(output, batch_size=7)
    loader = DataLoader(
        dataset,
        batch_size=None,
        num_workers=num_workers,
    )

    record_ids: list[int] = []

    for batch in loader:
        size = batch["target"].shape[0]

        assert 1 <= size <= 7
        assert batch["numerical"].shape == (size, 2)
        assert batch["categorical"].shape == (size, 1)
        assert batch["numerical"].dtype == torch.float32
        assert batch["categorical"].dtype == torch.int64
        assert batch["target"].dtype == torch.float32

        record_ids.extend(batch["record_id"].tolist())

    assert len(record_ids) == 53
    assert sorted(record_ids) == list(range(53))


def test_dataset_can_be_read_again(tmp_path: Path) -> None:
    """Yeni bir eğitim turunda veri yeniden okunabilmeli."""
    output = tmp_path / "dataset.parquet"
    build_parquet(BuilderConfig(output, rows=23, batch_size=10))

    dataset = SyntheticParquetDataset(output, batch_size=8)

    first = torch.cat([batch["record_id"] for batch in dataset])
    second = torch.cat([batch["record_id"] for batch in dataset])

    assert torch.equal(first, second)
    assert first.numel() == 23


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    """Olmayan dosya için anlaşılır hata verilmeli."""
    with pytest.raises(FileNotFoundError):
        SyntheticParquetDataset(tmp_path / "missing.parquet")


def test_invalid_batch_size_is_rejected(tmp_path: Path) -> None:
    """Geçersiz parça boyutu dosya açılmadan reddedilmeli."""
    with pytest.raises(ValueError):
        SyntheticParquetDataset(tmp_path / "unused.parquet", batch_size=0)