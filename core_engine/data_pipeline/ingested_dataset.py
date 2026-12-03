"""Read an ingested dataset directory (Parquet + schema + manifest) as batches.

The directory is produced by :func:`core_engine.data_pipeline.ingest.ingest_csv`.
Every hash in ``dataset_manifest.json`` is verified before any row is read.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset

from core_engine.data_pipeline.dataset import TensorBatch
from core_engine.data_pipeline.group_splitting import GroupSplitter
from core_engine.data_pipeline.ingest import (
    SCHEMA_FILE,
    manifest_parts,
    verify_dataset,
)
from core_engine.data_pipeline.schema import DatasetSchema
from core_engine.data_pipeline.splitting import (
    RecordSplitter,
    SplitConfig,
    SplitName,
)


def load_dataset_schema(dataset_dir: str | Path) -> tuple[DatasetSchema, dict]:
    """Verify the dataset directory and return ``(schema, manifest)``."""
    root = Path(dataset_dir)
    manifest = verify_dataset(root)
    return DatasetSchema.load(root / SCHEMA_FILE), manifest


def training_columns(schema: DatasetSchema) -> tuple[list[str], list[str]]:
    """Model inputs: numerical and categorical feature names, schema order."""
    numerical = [c.name for c in schema.numerical_features]
    categorical = [c.name for c in schema.categorical_features]
    if not numerical:
        raise ValueError("Schema needs at least one numerical feature to train.")
    if not categorical:
        raise ValueError("Schema needs at least one categorical feature to train.")
    return numerical, categorical


class IngestedParquetDataset(IterableDataset[TensorBatch]):
    """Batches of an ingested dataset, optionally restricted to one split.

    ``record_id`` is the single integer ``id`` column when the schema has
    one; otherwise the 0-based row position in the Parquet file (stable,
    because the file is hash-verified). ``sensitive`` columns are never
    model inputs. Target becomes 1.0 where it equals ``positive_label``.

    ``group_column`` (optional, default ``None`` = record split unchanged)
    switches to a group-based split: all rows sharing a value of that
    column land in the same split (see ``group_splitting``).
    """

    def __init__(
        self,
        dataset_dir: str | Path,
        batch_size: int = 1024,
        split: SplitName | None = None,
        split_config: SplitConfig | None = None,
        group_column: str | None = None,
    ) -> None:
        super().__init__()
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be an int.")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if split is not None and split not in ("train", "validation", "test"):
            raise ValueError("split must be train, validation, test or None.")

        self.dataset_dir = Path(dataset_dir)
        self.schema, self.manifest = load_dataset_schema(self.dataset_dir)
        self.parquet_path = self.dataset_dir / str(self.manifest["parquet_file"])
        # All parts in manifest order (one for single-file datasets).
        self.parquet_paths = [
            self.dataset_dir / str(p["file"]) for p in manifest_parts(self.manifest)
        ]
        # Dataset identity: equals the Parquet SHA-256 for single-part data.
        self.parquet_sha256 = str(
            self.manifest.get("dataset_sha256") or self.manifest["parquet_sha256"]
        )
        self.batch_size = batch_size
        self.split = split
        self.splitter = RecordSplitter(split_config)
        self.numerical_names, self.categorical_names = training_columns(self.schema)
        ids = [c for c in self.schema.id_columns if c.dtype == "int"]
        self.id_name = ids[0].name if len(ids) == 1 else None
        self.group_column = group_column
        self.group_splitter: GroupSplitter | None = None
        if group_column is not None:
            names = {c.name for c in self.schema.columns}
            if group_column not in names:
                raise ValueError(f"group_column {group_column!r} is not in the schema.")
            if group_column == self.schema.target.name:
                raise ValueError("group_column must not be the target.")
            self.group_splitter = GroupSplitter(self.splitter.config)
        self.cardinalities = [
            len(c.categories or ()) for c in self.schema.categorical_features
        ]

    def __iter__(self) -> Iterator[TensorBatch]:
        target_name = self.schema.target.name
        positive = self.schema.positive_label
        if self.schema.target.dtype == "float":

            def is_positive(value: object) -> bool:
                return float(value) == float(positive)  # type: ignore[arg-type]

        else:

            def is_positive(value: object) -> bool:
                return type(value) is type(positive) and value == positive

        columns = [*self.numerical_names, *self.categorical_names, target_name]
        if self.id_name is not None:
            columns.append(self.id_name)
        if self.group_column is not None and self.group_column not in columns:
            columns.append(self.group_column)
        offset = 0
        for batch in self._batches(columns):
            rows = batch.num_rows
            for name in columns:
                if batch.column(name).null_count:
                    raise ValueError(
                        f"Column {name!r} has missing values; "
                        "training needs complete rows."
                    )
            arrays = {
                name: batch.column(name).to_numpy(zero_copy_only=False)
                for name in columns
            }
            if self.id_name is not None:
                record_ids = arrays[self.id_name].astype(np.int64)
                if (record_ids < 0).any():
                    raise ValueError("id values must be non-negative.")
            else:
                record_ids = np.arange(offset, offset + rows, dtype=np.int64)
            offset += rows

            numerical = np.column_stack(
                [arrays[n] for n in self.numerical_names]
            ).astype(np.float32)
            if not np.isfinite(numerical).all():
                raise ValueError("Numerical features must be finite.")
            categorical = np.column_stack(
                [arrays[n] for n in self.categorical_names]
            ).astype(np.int64)
            targets = np.array(
                [is_positive(v) for v in arrays[target_name].tolist()],
                dtype=np.float32,
            )

            if self.split is not None:
                mask = self._split_mask(
                    record_ids,
                    None
                    if self.group_column is None
                    else arrays[self.group_column].tolist(),
                )
                if not mask.any():
                    continue
                record_ids = record_ids[mask]
                numerical = numerical[mask]
                categorical = categorical[mask]
                targets = targets[mask]

            yield TensorBatch(
                record_id=torch.from_numpy(record_ids.copy()),
                numerical=torch.from_numpy(np.ascontiguousarray(numerical)),
                categorical=torch.from_numpy(np.ascontiguousarray(categorical)),
                target=torch.from_numpy(targets),
            )

    def _batches(self, columns: list[str]) -> Iterator:
        """Record batches over all parts, in manifest order (row positions
        continue across parts)."""
        for path in self.parquet_paths:
            with pq.ParquetFile(path) as parquet_file:
                yield from parquet_file.iter_batches(
                    batch_size=self.batch_size, columns=columns, use_threads=False
                )

    def _split_mask(self, record_ids: np.ndarray, groups: list | None) -> np.ndarray:
        if self.group_splitter is not None:
            assert groups is not None
            assigned = self.group_splitter.assign_many(groups)
            return np.array([a == self.split for a in assigned], dtype=bool)
        return np.array(
            [self.splitter.assign(int(r)) == self.split for r in record_ids.tolist()],
            dtype=bool,
        )

    def column_values(self, name: str) -> list:
        """Values of any schema column for this split, in iteration order.

        Used for analysis columns that are never model inputs (e.g. a
        ``sensitive`` column for fairness reports). Missing values are kept
        as ``None``.
        """
        if name not in {c.name for c in self.schema.columns}:
            raise ValueError(f"Column {name!r} is not in the schema.")
        columns = [name]
        if self.id_name is not None and self.id_name != name:
            columns.append(self.id_name)
        if self.group_column is not None and self.group_column not in columns:
            columns.append(self.group_column)
        values: list = []
        offset = 0
        for batch in self._batches(columns):
            rows = batch.num_rows
            column = batch.column(name).to_pylist()
            if self.id_name is not None:
                record_ids = np.asarray(
                    batch.column(self.id_name).to_pylist(), dtype=np.int64
                )
            else:
                record_ids = np.arange(offset, offset + rows, dtype=np.int64)
            offset += rows
            if self.split is None:
                values.extend(column)
                continue
            groups = (
                None
                if self.group_column is None
                else batch.column(self.group_column).to_pylist()
            )
            mask = self._split_mask(record_ids, groups)
            values.extend(v for v, keep in zip(column, mask, strict=True) if keep)
        return values
