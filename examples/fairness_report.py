"""Kayıtlı model için kategori grupları arasında fairness farklarını yazdır.

Not: Bu veri setindeki kategori bir demografik özellik değildir; örnek
gösterim amacıyla grup olarak kullanılır. Varsayılan bölüm validation'dır.
Hiçbir dosya yazılmaz, model değiştirilmez.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from core_engine.data_pipeline.dataset import SyntheticParquetDataset
from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.features.prepared_batches import prepared_batches
from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.fairness import fairness_report
from core_engine.security.integrity import IntegrityError, sha256_file


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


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
    loaded.model.eval()
    with torch.inference_mode():
        for batch in prepared_batches(dataset, loaded.scaler):
            logits = loaded.model(batch["numerical"], batch["categorical"])
            predictions.extend(int(v) for v in (logits >= 0).tolist())
            targets.extend(int(t) for t in batch["target"].tolist())
            categories.extend(int(c) for c in batch["categorical"].reshape(-1).tolist())

    result = fairness_report(categories, predictions, targets)
    print(f"Bölüm: {args.split}  grup: kategori  kayıt: {len(targets)}")
    print("grup    kayıt   seçilme   FPR     FNR")
    for row in result.groups:
        print(
            f"{row.group!s:6s} {row.count:6d}   {result.selection_rates[row.group]:.3f}"
            f"   {_fmt(row.false_positive_rate)}   {_fmt(row.false_negative_rate)}"
        )
    print()
    print(f"Demografik eşitlik farkı : {result.demographic_parity_gap:.3f}")
    print(f"FPR farkı                : {_fmt(result.false_positive_rate_gap)}")
    print(f"FNR farkı                : {_fmt(result.false_negative_rate_gap)}")
    print(f"Eşitlenmiş olasılık farkı: {_fmt(result.equalized_odds_gap)}")
    if result.excluded_groups:
        print("Küçük olduğu için hariç:", result.excluded_groups)


if __name__ == "__main__":
    main()
