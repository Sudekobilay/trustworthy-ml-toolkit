"""Parquet üreticisinin temel davranış testleri."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from core_engine.data_pipeline.parquet_builder import (
    SYNTHETIC_SCHEMA,
    BuilderConfig,
    build_parquet,
)


def test_output_preserves_rows_schema_and_compression(tmp_path: Path) -> None:
    """Batch'e tam bölünmeyen satır sayısında da kayıt kaybı olmamalı."""
    output = tmp_path / "dataset.parquet"
    build_parquet(BuilderConfig(output, rows=23, batch_size=10))

    table = pq.read_table(output)
    metadata = pq.read_metadata(output)

    assert table.num_rows == 23
    assert table.schema.equals(SYNTHETIC_SCHEMA, check_metadata=True)
    assert metadata.num_row_groups == 3

    np.testing.assert_array_equal(
        table["record_id"].to_numpy(),
        np.arange(23),
    )

    assert set(table["target"].to_pylist()) <= {0, 1}
    assert set(table["category_id"].to_pylist()) <= {0, 1, 2, 3}

    for row_group_index in range(metadata.num_row_groups):
        group = metadata.row_group(row_group_index)
        for column_index in range(group.num_columns):
            assert group.column(column_index).compression == "SNAPPY"


def test_same_configuration_reproduces_data(tmp_path: Path) -> None:
    """Aynı ayarlar, dosya yolu farklı olsa da aynı veriyi üretmeli."""
    first = tmp_path / "first.parquet"
    second = tmp_path / "second.parquet"

    build_parquet(BuilderConfig(first, rows=100, batch_size=30, seed=7))
    build_parquet(BuilderConfig(second, rows=100, batch_size=30, seed=7))

    assert pq.read_table(first).equals(pq.read_table(second))


def test_existing_file_is_preserved(tmp_path: Path) -> None:
    """Mevcut dosya yanlışlıkla değiştirilmemeli."""
    output = tmp_path / "existing.parquet"
    output.write_bytes(b"existing-content")

    with pytest.raises(FileExistsError):
        build_parquet(BuilderConfig(output, rows=10))

    assert output.read_bytes() == b"existing-content"


@pytest.mark.parametrize(
    "settings",
    [
        {"rows": 0},
        {"rows": -1},
        {"batch_size": 0},
        {"seed": -1},
    ],
)
def test_invalid_configuration_is_rejected(
    tmp_path: Path,
    settings: dict[str, int],
) -> None:
    """Geçersiz ayarlar dosya üretiminden önce reddedilmeli."""
    with pytest.raises(ValueError):
        BuilderConfig(output_path=tmp_path / "invalid.parquet", **settings)