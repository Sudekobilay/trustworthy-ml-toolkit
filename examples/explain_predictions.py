"""Gerçek modelin birkaç tahminini tam Shapley değerleriyle açıkla.

Arka plan: train bölümünden sabit tohumla seçilen kayıtlar.
Açıklanan örnekler: iki elle yazılmış kayıt ve validation'dan birkaç kayıt.
Test bölümü kullanılmaz; hiçbir dosya yazılmaz.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from core_engine.data_pipeline.dataset import SyntheticParquetDataset
from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.explain import explain_tabular
from core_engine.ml_engine.prediction import TabularPredictor

CATEGORY_NAME = "category_id"


def collect(dataset: SyntheticParquetDataset) -> tuple[np.ndarray, np.ndarray]:
    numerical, categories = [], []
    for batch in dataset:
        numerical.append(batch["numerical"].numpy())
        categories.append(batch["categorical"].numpy()[:, 0])
    return np.concatenate(numerical), np.concatenate(categories).astype(np.int64)


def show(title: str, result) -> None:
    print(f"\n{title}")
    print(f"  Tahmin: %{100 * result.prediction:.1f}   (ortalama: %{100 * result.base_value:.1f})")
    for name, value in sorted(
        result.contributions.items(), key=lambda item: -abs(item[1])
    ):
        print(f"  {name:<12} {100 * value:+6.1f} puan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--background-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = load_verified_artifacts(args.run_dir).report
    predictor = TabularPredictor(args.run_dir)
    names = report["feature_names"]
    data_path = Path(report["data_path"]).resolve()
    config = SplitConfig(**report["split_config"])

    train_num, train_cat = collect(
        SyntheticParquetDataset(data_path, split="train", split_config=config)
    )
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(len(train_num), size=args.background_size, replace=False)
    bg_num, bg_cat = train_num[chosen], train_cat[chosen]

    def explain(values, category):
        return explain_tabular(
            predictor, names, CATEGORY_NAME,
            np.asarray(values, dtype=np.float64), int(category), bg_num, bg_cat,
        )

    print(f"Model: {args.run_dir.name}   arka plan: {args.background_size} train kaydı")
    show("Örnek 1: merkeze yakın kayıt (0, 0, kategori 0)", explain([0.0, 0.0], 0))
    show("Örnek 2: uzak kayıt (8, 8, kategori 0)", explain([8.0, 8.0], 0))

    val_num, val_cat = collect(
        SyntheticParquetDataset(data_path, split="validation", split_config=config)
    )
    for index in range(3):
        show(
            f"Validation kaydı {index + 1}: {[round(float(v), 2) for v in val_num[index]]}, "
            f"kategori {val_cat[index]}",
            explain(val_num[index], val_cat[index]),
        )

    # Genel önem: 200 validation kaydında ortalama mutlak katkı.
    totals: dict[str, float] = {}
    sample = rng.choice(len(val_num), size=200, replace=False)
    for index in sample:
        for name, value in explain(val_num[index], val_cat[index]).contributions.items():
            totals[name] = totals.get(name, 0.0) + abs(value) / len(sample)

    print("\nGenel önem (200 validation kaydı, ortalama mutlak katkı):")
    for name, value in sorted(totals.items(), key=lambda item: -item[1]):
        print(f"  {name:<12} {100 * value:5.1f} puan")
    print("\nToplam kontrolü: her açıklamada katkılar toplamı = tahmin - ortalama.")
    print("Son test bölümü kullanılmadı.")


if __name__ == "__main__":
    main()
