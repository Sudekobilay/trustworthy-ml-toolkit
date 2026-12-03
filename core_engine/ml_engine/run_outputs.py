"""Load one split of a saved run's data with model logits (analysis only).

Works for synthetic runs (``SyntheticParquetDataset``) and schema-trained
runs (``IngestedParquetDataset``, honouring ``split_group_column``). The data
file must match the hash recorded at training time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from core_engine.data_pipeline.dataset import SyntheticParquetDataset
from core_engine.data_pipeline.ingested_dataset import IngestedParquetDataset
from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.ml_engine.artifacts import LoadedArtifacts
from core_engine.security.integrity import IntegrityError, sha256_file


@dataclass(frozen=True)
class SplitOutputs:
    numerical: NDArray[np.float64]  # raw (unstandardized)
    categorical: NDArray[np.int64]
    targets: NDArray[np.int64]
    logits: NDArray[np.float64]
    groups: list | None


def split_dataset(report: dict, split: str, batch_size: int | None = None):
    """Dataset of one split exactly as used in training.

    Verifies the data hash and honours ``split_group_column`` (group split)
    for schema runs. Scripts should use this instead of building datasets.
    """
    return _dataset(report, split, batch_size)


def _dataset(report: dict, split: str, batch_size: int | None = None):
    data_path = Path(report["data_path"]).resolve()
    expected = report["preprocessing_provenance"]["source"]["sha256"]
    if sha256_file(data_path) != expected:
        raise IntegrityError("Data file does not match the model's training source.")
    config = SplitConfig(**report["split_config"])
    if "dataset_schema" in report:
        return IngestedParquetDataset(
            data_path.parent,
            split=split,  # type: ignore[arg-type]
            split_config=config,
            group_column=report.get("split_group_column"),
            **({} if batch_size is None else {"batch_size": batch_size}),
        )
    return SyntheticParquetDataset(  # type: ignore[arg-type]
        data_path,
        split=split,  # type: ignore[arg-type]
        split_config=config,
        **({} if batch_size is None else {"batch_size": batch_size}),
    )


def split_outputs(
    loaded: LoadedArtifacts, split: str, group_column: str | None = None
) -> SplitOutputs:
    """Raw features, targets, logits and (optional) group values of a split.

    ``group_column``: for schema runs any schema column (e.g. a ``sensitive``
    one); for synthetic runs only ``"category_id"`` is supported.
    """
    dataset = _dataset(loaded.report, split)
    numerical, categorical, targets, logits = [], [], [], []
    loaded.model.eval()
    with torch.inference_mode():
        for batch in dataset:
            raw = batch["numerical"].numpy().astype(np.float64)
            scaled = torch.from_numpy(loaded.scaler.transform(raw))
            logits.append(
                loaded.model(scaled, batch["categorical"]).numpy().astype(np.float64)
            )
            numerical.append(raw)
            categorical.append(batch["categorical"].numpy().astype(np.int64))
            targets.append(batch["target"].numpy().reshape(-1).astype(np.int64))
    if not numerical:
        raise ValueError(f"Split '{split}' is empty.")
    cats = np.concatenate(categorical)
    groups: list | None = None
    if group_column is not None:
        if isinstance(dataset, IngestedParquetDataset):
            groups = dataset.column_values(group_column)
        elif group_column == "category_id":
            groups = cats[:, 0].tolist()
        else:
            raise ValueError("Synthetic runs only support group 'category_id'.")
    return SplitOutputs(
        numerical=np.concatenate(numerical),
        categorical=cats,
        targets=np.concatenate(targets),
        logits=np.concatenate(logits).reshape(-1),
        groups=groups,
    )


def write_new_json(path: Path, payload: dict) -> Path:
    """Write JSON to a new file; refuse to overwrite an existing one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return path
