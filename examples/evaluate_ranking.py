"""Kayıtlı model için ROC-AUC, PR-AUC ve güvenilirlik tablosunu yazdır.

Varsayılan bölüm validation'dır. Hiçbir dosya yazılmaz, model değiştirilmez.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from core_engine.data_pipeline.dataset import SyntheticParquetDataset
from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.features.prepared_batches import prepared_batches
from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.ranking_metrics import (
    average_precision,
    reliability_table,
    roc_auc,
)
from core_engine.security.integrity import IntegrityError, sha256_file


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

    probabilities: list[float] = []
    targets: list[int] = []
    loaded.model.eval()
    with torch.inference_mode():
        for batch in prepared_batches(dataset, loaded.scaler):
            logits = loaded.model(batch["numerical"], batch["categorical"])
            probabilities.extend(torch.sigmoid(logits).tolist())
            targets.extend(int(t) for t in batch["target"].tolist())

    positives = sum(targets)
    print(f"Bölüm: {args.split}  kayıt: {len(targets)}  pozitif: {positives}")
    print(f"ROC-AUC: {roc_auc(probabilities, targets):.4f}")
    print(
        f"PR-AUC (average precision): {average_precision(probabilities, targets):.4f}"
    )
    print(f"PR-AUC şans düzeyi (pozitif oranı): {positives / len(targets):.4f}")
    print()
    print("Güvenilirlik tablosu")
    print("aralık        kayıt   ort. olasılık   gerçek oran")
    for row in reliability_table(probabilities, targets):
        print(
            f"{row.lower:.1f}-{row.upper:.1f}   {row.count:7d}"
            f"   {row.mean_probability:13.3f}   {row.positive_rate:11.3f}"
        )


if __name__ == "__main__":
    main()
