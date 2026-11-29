"""Üretilen verinin PyTorch üzerinden okunma örneği."""

from torch.utils.data import DataLoader

from core_engine.data_pipeline.dataset import SyntheticParquetDataset


def main() -> None:
    dataset = SyntheticParquetDataset(
        parquet_path="data/synthetic_v1.parquet",
        batch_size=1024,
    )

    # Dataset zaten batch ürettiği için tekrar batch oluşturulmaz.
    loader = DataLoader(
        dataset,
        batch_size=None,
        num_workers=0,
    )

    total_rows = 0

    for index, batch in enumerate(loader):
        total_rows += batch["target"].shape[0]

        if index == 0:
            print("İlk batch:")
            print("Sayısal:", batch["numerical"].shape)
            print("Kategorik:", batch["categorical"].shape)
            print("Hedef:", batch["target"].shape)
            print("İlk 5 kayıt kimliği:", batch["record_id"][:5].tolist())

    print("Toplam okunan kayıt:", total_rows)


if __name__ == "__main__":
    # Windows'ta çoklu worker kullanımına uygun giriş noktası.
    main()