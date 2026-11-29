"""Parquet, ön işleme ve PyTorch modelini birlikte çalıştır."""

import torch

from core_engine.data_pipeline.dataset import SyntheticParquetDataset
from core_engine.features.standardization import StreamingStandardizer
from core_engine.ml_engine.models import TabularMLP


def main() -> None:
    torch.manual_seed(42)

    scaler = StreamingStandardizer.load(
        "artifacts/preprocessing/standardizer_v1.json",
        expected_feature_names=["feature_1", "feature_2"],
    )

    dataset = SyntheticParquetDataset(
        "data/synthetic_v1.parquet",
        batch_size=1024,
        split="train",
    )
    batch = next(iter(dataset))

    numerical = torch.from_numpy(
        scaler.transform(batch["numerical"].numpy())
    )

    model = TabularMLP(
        numerical_features=2,
        categorical_cardinalities=[4],
        embedding_dims=[3],
        hidden_dims=(32, 16),
    )
    model.eval()

    with torch.inference_mode():
        logits = model(numerical, batch["categorical"])
        probabilities = torch.sigmoid(logits)

    parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )

    print(model)
    print("\nParametre sayısı:", parameter_count)
    print("Sayısal girdi:", tuple(numerical.shape))
    print("Kategorik girdi:", tuple(batch["categorical"].shape))
    print("Logit boyutu:", tuple(logits.shape))
    print("İlk 5 olasılık:", probabilities[:5].tolist())
    print("\nModel henüz eğitilmedi; bu çıktılar başarı ölçümü değildir.")


if __name__ == "__main__":
    main()