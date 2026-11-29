"""Sayısal ve kategorik özellikler için PyTorch MLP modeli."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class TabularMLP(nn.Module):
    """Sayısal girdileri ve kategorik embedding'leri birlikte işler.

    Girdiler:
        numerical: [batch, numerical_features], float32
        categorical: [batch, categorical_features], int64

    Çıktı:
        logits: [batch]

    Kategori kimlikleri her sütun için 0 ile cardinality - 1
    arasında olmalıdır. Bu sürüm bilinmeyen kategori işlemez.
    """

    def __init__(
        self,
        numerical_features: int,
        categorical_cardinalities: Sequence[int],
        embedding_dims: Sequence[int],
        hidden_dims: Sequence[int] = (32, 16),
    ) -> None:
        super().__init__()

        self._validate_positive_int(
            numerical_features,
            "numerical_features",
        )

        cardinalities = tuple(categorical_cardinalities)
        dimensions = tuple(embedding_dims)
        hidden = tuple(hidden_dims)

        if not cardinalities:
            raise ValueError("En az bir kategorik özellik gereklidir.")

        if len(cardinalities) != len(dimensions):
            raise ValueError(
                "Kategori sayıları ve embedding boyutları eşleşmelidir."
            )

        for value in cardinalities:
            self._validate_positive_int(value, "category cardinality")

        for value in dimensions:
            self._validate_positive_int(value, "embedding dimension")

        for value in hidden:
            self._validate_positive_int(value, "hidden dimension")

        self.numerical_features = numerical_features
        self.categorical_cardinalities = cardinalities

        self.embeddings = nn.ModuleList(
            [
                nn.Embedding(cardinality, dimension)
                for cardinality, dimension in zip(
                    cardinalities,
                    dimensions,
                    strict=True,
                )
            ]
        )

        input_dim = numerical_features + sum(dimensions)
        layers: list[nn.Module] = []

        for output_dim in hidden:
            layers.extend(
                [
                    nn.Linear(input_dim, output_dim),
                    nn.ReLU(),
                ]
            )
            input_dim = output_dim

        layers.append(nn.Linear(input_dim, 1))
        self.network = nn.Sequential(*layers)

    @staticmethod
    def _validate_positive_int(value: int, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} tam sayı olmalıdır.")

        if value <= 0:
            raise ValueError(f"{name} sıfırdan büyük olmalıdır.")

    def forward(
        self,
        numerical: torch.Tensor,
        categorical: torch.Tensor,
    ) -> torch.Tensor:
        """Girdileri doğrula, birleştir ve logit üret."""
        if numerical.ndim != 2 or categorical.ndim != 2:
            raise ValueError("Girdiler iki boyutlu olmalıdır.")

        if numerical.shape[0] != categorical.shape[0]:
            raise ValueError("Girdilerin batch boyutları eşleşmiyor.")

        if numerical.shape[1] != self.numerical_features:
            raise ValueError("Sayısal özellik sayısı eşleşmiyor.")

        if categorical.shape[1] != len(self.embeddings):
            raise ValueError("Kategorik özellik sayısı eşleşmiyor.")

        if numerical.dtype != torch.float32:
            raise TypeError("Sayısal girdiler float32 olmalıdır.")

        if categorical.dtype != torch.int64:
            raise TypeError("Kategorik girdiler int64 olmalıdır.")

        if numerical.device != categorical.device:
            raise ValueError("Girdiler aynı cihazda olmalıdır.")

        if numerical.device != next(self.parameters()).device:
            raise ValueError("Model ve girdiler aynı cihazda olmalıdır.")

        if not torch.isfinite(numerical).all().item():
            raise ValueError("Sayısal girdiler NaN veya sonsuz içeremez.")

        embedded_features: list[torch.Tensor] = []

        for index, embedding in enumerate(self.embeddings):
            values = categorical[:, index]
            cardinality = self.categorical_cardinalities[index]

            if ((values < 0) | (values >= cardinality)).any().item():
                raise ValueError(
                    f"{index}. kategorik sütunda geçersiz kategori kimliği."
                )

            embedded_features.append(embedding(values))

        combined = torch.cat(
            [numerical, *embedded_features],
            dim=1,
        )

        # squeeze(-1), batch tek kayıt olsa da batch boyutunu korur.
        return self.network(combined).squeeze(-1)