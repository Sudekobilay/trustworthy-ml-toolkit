"""Train a TabularMLP on an ingested dataset and bind its schema to the run.

The run directory has the same three integrity-checked files as the
synthetic runs (``model_state.pt``, ``preprocessing.json``, ``report.json``)
so every existing loader and bundle keeps working. The DatasetSchema is
embedded in ``report.json`` (``dataset_schema`` + ``dataset_schema_sha256``)
and is therefore covered by ``integrity_manifest.json``; so is the data
lineage record (``report["lineage"]``, see ``lineage.py``).
"""

from __future__ import annotations

import copy
import json
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from importlib.metadata import version
from pathlib import Path

import torch

from core_engine.data_pipeline.group_splitting import GROUP_SPLIT_ALGORITHM
from core_engine.data_pipeline.ingested_dataset import IngestedParquetDataset
from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.features.prepared_batches import prepared_batches
from core_engine.features.standardization import StreamingStandardizer
from core_engine.ml_engine.environment import environment_info
from core_engine.ml_engine.imputation import fit_imputation
from core_engine.ml_engine.lineage import (
    build_lineage,
    compute_split_counts,
    dataset_lineage_from_manifest,
)
from core_engine.ml_engine.models import TabularMLP
from core_engine.ml_engine.training import run_epoch
from core_engine.security.integrity import build_manifest

RUN_FILES = ["model_state.pt", "preprocessing.json", "report.json"]


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    epochs: int = 10
    learning_rate: float = 0.001
    batch_size: int = 1024
    hidden_dims: list[int] = field(default_factory=lambda: [32, 16])


def _embedding_dim(cardinality: int) -> int:
    return max(1, min(8, (cardinality + 1) // 2))


def _write_json(path: Path, data: object) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def train_from_dataset(
    dataset_dir: str | Path,
    runs_root: str | Path,
    config: TrainingConfig | None = None,
    split_config: SplitConfig | None = None,
    group_column: str | None = None,
) -> Path:
    """Train on the ``train`` split, select by validation loss, save the run.

    Returns the new run directory (created under ``runs_root``). The test
    split is never read. ``group_column`` (default ``None``) enables the
    group-based split; it is then recorded as ``split_group_column``.
    """
    config = config or TrainingConfig()
    split_config = split_config or SplitConfig(seed=config.seed)
    torch.manual_seed(config.seed)

    def dataset(split: str) -> IngestedParquetDataset:
        return IngestedParquetDataset(
            dataset_dir,
            batch_size=config.batch_size,
            split=split,  # type: ignore[arg-type]
            split_config=split_config,
            group_column=group_column,
        )

    training, validation = dataset("train"), dataset("validation")
    schema = training.schema
    numerical_names = training.numerical_names
    categorical_names = training.categorical_names

    scaler = StreamingStandardizer().fit(b["numerical"].numpy() for b in training)
    # Serving-time imputation values (train split only; see imputation.py).
    imputation = fit_imputation(
        schema,
        (
            {"numerical": b["numerical"].numpy(), "categorical": b["categorical"].numpy()}
            for b in training
        ),
    )

    model_config = {
        "numerical_features": len(numerical_names),
        "categorical_cardinalities": training.cardinalities,
        "embedding_dims": [_embedding_dim(c) for c in training.cardinalities],
        "hidden_dims": list(config.hidden_dims),
    }
    model = TabularMLP(**model_config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    initial = run_epoch(model, prepared_batches(validation, scaler))
    best_epoch, best_metrics = 0, initial
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, object]] = []
    for epoch in range(1, config.epochs + 1):
        train_metrics = run_epoch(model, prepared_batches(training, scaler), optimizer)
        val_metrics = run_epoch(model, prepared_batches(validation, scaler))
        improved = val_metrics.loss < best_metrics.loss
        if improved:
            best_epoch, best_metrics = epoch, val_metrics
            best_state = copy.deepcopy(model.state_dict())
        history.append(
            {
                "epoch": epoch,
                "train": asdict(train_metrics),
                "validation": asdict(val_metrics),
                "improved": improved,
            }
        )

    root = Path(runs_root)
    root.mkdir(parents=True, exist_ok=True)
    run_directory = Path(tempfile.mkdtemp(prefix="tabular_", dir=root))
    try:
        torch.save(best_state, run_directory / "model_state.pt")
        scaler.save(run_directory / "preprocessing.json", feature_names=numerical_names)
        report = {
            "format_version": 1,
            "status": "completed",
            "task": f"{schema.name}_binary_classification",
            "model_type": "TabularMLP",
            "model_config": model_config,
            "feature_names": numerical_names,
            "categorical_feature_names": categorical_names,
            "target_name": schema.target.name,
            "positive_label": schema.positive_label,
            "dataset_schema": schema.to_dict(),
            "imputation": imputation,
            "dataset_schema_sha256": schema.schema_sha256,
            "dataset": {
                "schema_name": schema.name,
                "schema_version": schema.version,
                "parquet_file": training.parquet_path.name,
                "parquet_sha256": training.parquet_sha256,
                "rows": training.manifest.get("rows"),
                "record_id": training.id_name or "row_index",
            },
            "training_config": {
                "seed": config.seed,
                "epochs": config.epochs,
                "learning_rate": config.learning_rate,
                "batch_size": config.batch_size,
                "optimizer": "Adam",
                "shuffle": False,
            },
            "split_config": asdict(split_config),
            "data_path": str(training.parquet_path),
            # Same shape as synthetic runs so metadata.py finds the source hash.
            "preprocessing_provenance": {
                "fit_split": "train",
                "feature_names": numerical_names,
                "training_samples": scaler.n_samples_seen_,
                "source": {"sha256": training.parquet_sha256},
            },
            "selection_metric": "validation_loss",
            "best_epoch": best_epoch,
            "best_validation": asdict(best_metrics),
            "initial_validation": asdict(initial),
            "history": history,
            "artifacts": {
                "weights": "model_state.pt",
                "preprocessing": "preprocessing.json",
            },
            "versions": {
                "project": version("trustworthy-ml-toolkit"),
                "torch": torch.__version__,
                "numpy": version("numpy"),
                "pyarrow": version("pyarrow"),
            },
            "environment": environment_info(),
            "test_evaluated": False,
        }
        if group_column is not None:
            report["split_group_column"] = group_column
            report["split_algorithm"] = GROUP_SPLIT_ALGORITHM
        # Lineage lives inside report.json so integrity_manifest.json covers it.
        split_record = {
            "algorithm": GROUP_SPLIT_ALGORITHM
            if group_column is not None
            else "record-split-v1",
            "seed": split_config.seed,
            "ratios": [
                split_config.train_ratio,
                split_config.validation_ratio,
                split_config.test_ratio,
            ],
            "group_column": group_column,
            "record_id": training.id_name or "row_index",
            "splits": compute_split_counts(dataset),
        }
        report["lineage"] = build_lineage(
            report,
            run_directory / "preprocessing.json",
            dataset_lineage_from_manifest(Path(dataset_dir), training.manifest),
            split_record,
        )
        _write_json(run_directory / "report.json", report)
        _write_json(
            run_directory / "integrity_manifest.json",
            build_manifest(run_directory, RUN_FILES),
        )
    except BaseException:
        shutil.rmtree(run_directory, ignore_errors=True)
        raise
    return run_directory
