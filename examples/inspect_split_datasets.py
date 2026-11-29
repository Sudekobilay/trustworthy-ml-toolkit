"""Her veri bölümünün PyTorch üzerinden okunduğunu doğrular."""

from core_engine.data_pipeline.dataset import SyntheticParquetDataset
from core_engine.data_pipeline.splitting import SplitConfig


def main() -> None:
    # Üç okuyucu da aynı ayrım ayarlarını kullanır.
    config = SplitConfig(seed=42)
    total = 0

    for name in ("train", "validation", "test"):
        dataset = SyntheticParquetDataset(
            "data/synthetic_v1.parquet",
            batch_size=1024,
            split=name,
            split_config=config,
        )

        count = sum(batch["target"].numel() for batch in dataset)
        print(f"{name}: {count} kayıt")
        total += count

    print(f"Toplam: {total} kayıt")


if __name__ == "__main__":
    main()