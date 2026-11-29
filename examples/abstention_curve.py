"""Kayıtlı model için kaçınma payına göre kapsama ve doğruluğu yazdır.

Varsayılan bölüm validation'dır. Hiçbir dosya yazılmaz, model değiştirilmez.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from core_engine.data_pipeline.dataset import SyntheticParquetDataset
from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.features.prepared_batches import prepared_batches
from core_engine.ml_engine.abstention import selective_curve
from core_engine.ml_engine.artifacts import load_verified_artifacts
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

    margins = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]
    print(f"Bölüm: {args.split}  kayıt: {len(targets)}")
    print("kaçınma payı   kapsama   yanıtlanan doğruluk")
    for point in selective_curve(probabilities, targets, margins):
        accuracy = "-" if point.accuracy is None else f"{point.accuracy:.4f}"
        print(f"{point.abstain_margin:12.2f}   {point.coverage:7.3f}   {accuracy:>19s}")
    print()
    print("Pay p, |olasılık - 0.5| < p olan kayıtlarda tahmin verilmez demektir.")


if __name__ == "__main__":
    main()
