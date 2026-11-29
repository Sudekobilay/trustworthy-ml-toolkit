"""Kaydedilmiş modelin yüklenmesini ve metriklerini doğrula."""

from __future__ import annotations

import argparse
import math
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

    validation = SyntheticParquetDataset(
        report["data_path"],
        batch_size=report["training_config"]["batch_size"],
        split="validation",
        split_config=SplitConfig(**report["split_config"]),
    )

    metrics = run_epoch(
        loaded.model,
        prepared_batches(validation, loaded.scaler),
    )
    expected = report["best_validation"]

    if metrics.samples != expected["samples"]:
        raise AssertionError("Doğrulama kayıt sayısı raporla eşleşmiyor.")

    if not math.isclose(metrics.loss, expected["loss"], abs_tol=1e-6):
        raise AssertionError("Doğrulama kaybı raporla eşleşmiyor.")

    if not math.isclose(
        metrics.accuracy,
        expected["accuracy"],
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise AssertionError("Doğrulama doğruluğu raporla eşleşmiyor.")

    # İki bağımsız yüklemenin aynı girdide aynı çıktıyı verdiğini kontrol et.
    second = load_artifacts(args.run_dir)
    sample = next(iter(validation))

    numerical = torch.from_numpy(
        loaded.scaler.transform(sample["numerical"].numpy())
    )
    second_numerical = torch.from_numpy(
        second.scaler.transform(sample["numerical"].numpy())
    )

    with torch.inference_mode():
        first_logits = loaded.model(numerical, sample["categorical"])
        second_logits = second.model(
            second_numerical,
            sample["categorical"],
        )

    torch.testing.assert_close(
        first_logits,
        second_logits,
        rtol=0.0,
        atol=0.0,
    )

    print("Seçilen epoch:", report["best_epoch"])
    print("Doğrulama kaydı:", metrics.samples)
    print(f"Doğrulama kaybı: {metrics.loss:.6f}")
    print(f"Doğrulama doğruluğu: {metrics.accuracy:.4f}")
    print("Raporla metrik eşleşmesi: BAŞARILI")
    print("İki bağımsız yüklemede tahmin eşleşmesi: BAŞARILI")
    print("Test bölümü kullanılmadı.")


if __name__ == "__main__":
    main()