"""Eğitim dönüşümünü kaydet ve yeniden yükleyerek doğrula."""

import numpy as np

from core_engine.data_pipeline.dataset import SyntheticParquetDataset
from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.features.standardization import StreamingStandardizer


def main() -> None:
    feature_names = ["feature_1", "feature_2"]

    training = SyntheticParquetDataset(
        "data/synthetic_v1.parquet",
        split="train",
        split_config=SplitConfig(seed=42),
    )

    scaler = StreamingStandardizer().fit(
        batch["numerical"].numpy() for batch in training
    )

    path = scaler.save(
        "artifacts/preprocessing/standardizer_v1.json",
        feature_names=feature_names,
    )

    restored = StreamingStandardizer.load(
        path,
        expected_feature_names=feature_names,
    )

    sample = np.array([[0.5, -0.5]], dtype=np.float32)

    original_result = scaler.transform(sample)
    restored_result = restored.transform(sample)

    np.testing.assert_array_equal(original_result, restored_result)

    print("Dosya:", path)
    print("Öğrenilen kayıt:", restored.n_samples_seen_)
    print("Özellik sırası:", feature_names)
    print("Yeniden yüklenen dönüşüm:", restored_result)
    print("Kaydetme / yükleme kontrolü: BAŞARILI")


if __name__ == "__main__":
    main()