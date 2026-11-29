"""Üç modeli karşılaştır, metrikleri ve lojistik modeli kaydet."""

from __future__ import annotations

import argparse
import copy
import json
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

from core_engine.data_pipeline.dataset import SyntheticParquetDataset
from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.features.prepared_batches import prepared_batches
from core_engine.ml_engine.artifacts import (
    load_verified_artifacts as load_artifacts,
)
from core_engine.ml_engine.baselines import (
    ConstantBinaryModel,
    TabularLogisticRegression,
)
from core_engine.ml_engine.evaluation import evaluate_binary
from core_engine.ml_engine.training import run_epoch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    loaded = load_artifacts(args.run_dir)
    report = loaded.report
    split_config = SplitConfig(**report["split_config"])

    training = SyntheticParquetDataset(
        report["data_path"],
        batch_size=report["training_config"]["batch_size"],
        split="train",
        split_config=split_config,
    )
    validation = SyntheticParquetDataset(
        report["data_path"],
        batch_size=report["training_config"]["batch_size"],
        split="validation",
        split_config=split_config,
    )

    baseline = ConstantBinaryModel.from_targets(
        batch["target"] for batch in training
    )

    torch.manual_seed(42)
    logistic = TabularLogisticRegression()
    optimizer = torch.optim.Adam(logistic.parameters(), lr=0.01)

    best_metrics = run_epoch(
        logistic,
        prepared_batches(validation, loaded.scaler),
    )
    best_state = copy.deepcopy(logistic.state_dict())
    best_epoch = 0
    history: list[dict[str, object]] = []

    for epoch in range(1, 11):
        train_metrics = run_epoch(
            logistic,
            prepared_batches(training, loaded.scaler),
            optimizer,
        )
        validation_metrics = run_epoch(
            logistic,
            prepared_batches(validation, loaded.scaler),
        )

        if validation_metrics.loss < best_metrics.loss:
            best_metrics = validation_metrics
            best_state = copy.deepcopy(logistic.state_dict())
            best_epoch = epoch

        history.append(
            {
                "epoch": epoch,
                "train": asdict(train_metrics),
                "validation": asdict(validation_metrics),
            }
        )

        print(
            f"Logistic epoch {epoch:02d} "
            f"| train_loss={train_metrics.loss:.6f} "
            f"| val_loss={validation_metrics.loss:.6f}"
        )

    logistic.load_state_dict(best_state)

    results: dict[str, object] = {}

    print(f"\nLojistik regresyonun seçilen epoch'u: {best_epoch}")

    for name, model in (
        ("constant", baseline),
        ("logistic", logistic),
        ("mlp", loaded.model),
    ):
        metrics = evaluate_binary(
            model,
            prepared_batches(validation, loaded.scaler),
        )
        parameters = sum(p.numel() for p in model.parameters())

        results[name] = {
            "metrics": asdict(metrics),
            "parameters": parameters,
        }

        print(
            f"\n{name} | loss={metrics.loss:.6f} "
            f"| accuracy={metrics.accuracy:.4f}"
        )
        print(
            f"precision={metrics.precision:.4f} "
            f"| recall={metrics.recall:.4f} "
            f"| F1={metrics.f1:.4f}"
        )
        print(
            f"TN={metrics.true_negative} FP={metrics.false_positive} "
            f"FN={metrics.false_negative} TP={metrics.true_positive}"
        )

    root = Path("artifacts/comparisons")
    root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="binary_", dir=root))

    torch.save(logistic.state_dict(), output / "logistic_state.pt")
    loaded.scaler.save(
        output / "preprocessing.json",
        feature_names=report["feature_names"],
    )

    comparison = {
        "format_version": 1,
        "source_mlp_run": str(args.run_dir.resolve()),
        "evaluation_split": "validation",
        "probability_threshold": 0.5,
        "undefined_metric_policy": "zero",
        "split_config": asdict(split_config),
        "feature_names": report["feature_names"],
        "logistic_config": {
            "numerical_features": 2,
            "category_count": 4,
        },
        "logistic_training": {
            "seed": 42,
            "epochs": 10,
            "learning_rate": 0.01,
            "optimizer": "Adam",
            "best_epoch": best_epoch,
            "selection_metric": "validation_loss",
        },
        "logistic_history": history,
        "results": results,
        "test_evaluated": False,
    }

    (output / "comparison.json").write_text(
        json.dumps(
            comparison,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print("\nKarşılaştırma klasörü:", output)
    print("Test bölümü kullanılmadı.")


if __name__ == "__main__":
    main()