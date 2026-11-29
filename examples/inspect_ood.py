"""Eğitim dağılımından uzaklık ölçümünü örnek girdilerde göster."""

import numpy as np

from core_engine.data_pipeline.dataset import SyntheticParquetDataset
from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.security.ood import MahalanobisDetector


def main() -> None:
    training = SyntheticParquetDataset(
        "data/synthetic_v1.parquet",
        split="train",
        split_config=SplitConfig(seed=42),
    )

    detector = MahalanobisDetector().fit(
        batch["numerical"].numpy() for batch in training
    )

    samples = np.array(
        [
            [0.0, 0.0],
            [1.0, -1.0],
            [8.0, 8.0],
        ],
        dtype=np.float64,
    )
    scores = detector.score_samples(samples)

    print("Öğrenilen eğitim kaydı:", detector.n_samples_seen_)

    for sample, score in zip(samples, scores, strict=True):
        print(f"Girdi: {sample.tolist()} | kareli uzaklık: {score:.4f}")

    print("\nHenüz eşik seçilmedi; otomatik kabul veya ret uygulanmıyor.")
    print("Kategorik özellik bu ölçümde değerlendirilmedi.")


if __name__ == "__main__":
    main()