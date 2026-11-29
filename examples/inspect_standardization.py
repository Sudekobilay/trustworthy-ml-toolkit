"""İstatistikleri yalnızca eğitim kayıtlarından öğrenme örneği."""

from core_engine.data_pipeline.dataset import SyntheticParquetDataset
from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.features.standardization import StreamingStandardizer


def main() -> None:
    split_config = SplitConfig(seed=42)

    training = SyntheticParquetDataset(
        "data/synthetic_v1.parquet",
        split="train",
        split_config=split_config,
    )

    scaler = StreamingStandardizer().fit(
        batch["numerical"].numpy() for batch in training
    )

    print("İstatistik öğrenilen kayıt:", scaler.n_samples_seen_)
    print("Eğitim ortalamaları:", scaler.mean_)
    print("Eğitim ölçekleri:", scaler.scale_)

    validation = SyntheticParquetDataset(
        "data/synthetic_v1.parquet",
        split="validation",
        split_config=split_config,
    )

    first_batch = next(iter(validation))
    original = first_batch["numerical"].numpy()
    transformed = scaler.transform(original)

    print("\nDoğrulama: ilk 3 kayıt")
    print("Orijinal:")
    print(original[:3])
    print("Dönüştürülmüş:")
    print(transformed[:3])

    print("\nÖğrenilen kayıt sayısı hâlâ:", scaler.n_samples_seen_)


if __name__ == "__main__":
    main()