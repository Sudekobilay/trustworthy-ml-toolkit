"""Kayıtlı model için kategori ve özellik dilimlerine göre hata analizi.

Varsayılan bölüm validation'dır. Hiçbir dosya yazılmaz, model değiştirilmez.
Sayısal dilimler (Q1 en düşük, Q4 en yüksek) ölçeklenmiş değerlerden alınır;
ölçekleme sırayı korur, bu yüzden dilimler ham değerlerle aynıdır.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from core_engine.data_pipeline.dataset import SyntheticParquetDataset
from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.features.prepared_batches import prepared_batches
from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.error_analysis import (
    GroupErrors,
    group_errors,
    quantile_groups,
)
from core_engine.security.integrity import IntegrityError, sha256_file


def _rate(value: float | None) -> str:
    return "   -  " if value is None else f"{value:6.3f}"


def show(title: str, rows: list[GroupErrors]) -> None:
    print(title)
    print("grup        kayıt   hata    FPR     FNR")
    for row in rows:
        print(
            f"{str(row.group):10s} {row.count:6d}  {row.error_rate:6.3f}"
            f"  {_rate(row.false_positive_rate)}  {_rate(row.false_negative_rate)}"
        )
    print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()

    loaded = load_verified_artifacts(args.run_dir.resolve())
    report = loaded.report
    data_path = Path(report["data_path"]).resolve()
    expected = report["preprocessing_provenance"]["source"]["sha256"]
    if sha256_file(data_path) != expected:
        raise IntegrityError("Veri dosyası modelin eğitim kaynağıyla eşleşmiyor.")

    dataset = SyntheticParquetDataset(
        data_path,
        split=args.split,
        split_config=SplitConfig(**report["split_config"]),
    )

    predictions: list[int] = []
    targets: list[int] = []
    categories: list[int] = []
    numerical: list[list[float]] = []
    loaded.model.eval()
    with torch.inference_mode():
        for batch in prepared_batches(dataset, loaded.scaler):
            logits = loaded.model(batch["numerical"], batch["categorical"])
            predictions.extend(int(v) for v in (logits >= 0).tolist())
            targets.extend(int(t) for t in batch["target"].tolist())
            categories.extend(int(c) for c in batch["categorical"].reshape(-1).tolist())
            numerical.extend(batch["numerical"].tolist())

    overall = group_errors(["tümü"] * len(targets), predictions, targets)
    show(f"Bölüm: {args.split}", overall)
    show("Kategoriye göre", group_errors(categories, predictions, targets))
    for index, name in enumerate(report["feature_names"]):
        column = [row[index] for row in numerical]
        labels = [f"Q{q + 1}" for q in quantile_groups(column, quantiles=4)]
        show(f"{name} dilimlerine göre", group_errors(labels, predictions, targets))


if __name__ == "__main__":
    main()
