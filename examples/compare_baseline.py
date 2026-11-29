"""Kaydedilmiş MLP ile sabit referans modeli karşılaştır."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch

from core_engine.data_pipeline.dataset import (
    SyntheticParquetDataset,
    TensorBatch,
)
from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.features.standardization import StreamingStandardizer
from core_engine.ml_engine.artifacts import (
    load_verified_artifacts as load_artifacts,
)
from core_engine.ml_engine.baselines import ConstantBinaryModel
from core_engine.ml_engine.training import run_epoch


def prepared_batches(
    dataset: SyntheticParquetDataset,
    scaler: StreamingStandardizer,
) -> Iterator[TensorBatch]:
    for batch in dataset:
        yield TensorBatch(
            record_id=batch["record_id"],
            numerical=torch.from_numpy(
                scaler.transform(batch["numerical"].numpy())
            ),
            categorical=batch["categorical"],
            target=batch["target"],
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    loaded = load_artifacts(args.run_dir)
    report = loaded.report

    split_config = SplitConfig(**report["split_config"])
    batch_size = report["training_config"]["batch_size"]

    training = SyntheticParquetDataset(
        report["data_path"],
        batch_size=batch_size,
        split="train",
        split_config=split_config,
    )
    validation = SyntheticParquetDataset(
        report["data_path"],
        batch_size=batch_size,
        split="validation",
        split_config=split_config,
    )

    # Referans model yalnızca eğitim etiketlerinden öğrenir.
    baseline = ConstantBinaryModel.from_targets(
        batch["target"] for batch in training
    )

    baseline_metrics = run_epoch(
        baseline,
        prepared_batches(validation, loaded.scaler),
    )
    mlp_metrics = run_epoch(
        loaded.model,
        prepared_batches(validation, loaded.scaler),
    )

    probability = torch.sigmoid(baseline.constant_logit).item()

    print(f"Referans modelin sabit olasılığı: {probability:.6f}")
    print(f"Doğrulama kayıt sayısı: {mlp_metrics.samples}")

    print(
        f"\nSabit model | loss={baseline_metrics.loss:.6f} "
        f"| accuracy={baseline_metrics.accuracy:.4f}"
    )
    print(
        f"MLP         | loss={mlp_metrics.loss:.6f} "
        f"| accuracy={mlp_metrics.accuracy:.4f}"
    )

    improvement = (
        mlp_metrics.accuracy - baseline_metrics.accuracy
    ) * 100

    print(f"\nMLP doğruluk farkı: {improvement:+.2f} yüzde puan")
    print(
        "MLP kayıp farkı: "
        f"{mlp_metrics.loss - baseline_metrics.loss:+.6f}"
    )
    print("Kayıpta daha düşük değer daha iyidir.")
    print("Test bölümü kullanılmadı.")


if __name__ == "__main__":
    main()