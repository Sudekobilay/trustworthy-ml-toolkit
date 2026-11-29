"""Sabit olasılık ve lojistik regresyon referans modelleri."""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch import nn


class ConstantBinaryModel(nn.Module):
    """Bütün kayıtlara aynı pozitif sınıf olasılığını verir."""

    def __init__(self, probability: float) -> None:
        super().__init__()

        if not math.isfinite(probability) or not 0 < probability < 1:
            raise ValueError("Olasılık sonlu ve 0 ile 1 arasında olmalıdır.")

        logit = math.log(probability) - math.log1p(-probability)

        self.register_buffer(
            "constant_logit",
            torch.tensor(logit, dtype=torch.float32),
        )

    @classmethod
    def from_targets(
        cls,
        target_batches: Iterable[torch.Tensor],
    ) -> ConstantBinaryModel:
        """Sabit olasılığı yalnızca verilen eğitim etiketlerinden öğren."""
        positives = 0
        samples = 0

        for targets in target_batches:
            if targets.ndim != 1:
                raise ValueError("Etiketler tek boyutlu olmalıdır.")

            if not ((targets == 0) | (targets == 1)).all().item():
                raise ValueError("Etiketler yalnızca 0 veya 1 içermelidir.")

            positives += int(targets.sum().item())
            samples += targets.numel()

        if samples == 0:
            raise ValueError("En az bir eğitim etiketi gereklidir.")

        probability = (positives + 1) / (samples + 2)
        return cls(probability)

    def forward(
        self,
        numerical: torch.Tensor,
        categorical: torch.Tensor,
    ) -> torch.Tensor:
        """Her kayıt için aynı logiti döndür."""
        if numerical.ndim != 2 or categorical.ndim != 2:
            raise ValueError("Girdiler iki boyutlu olmalıdır.")

        if numerical.shape[0] != categorical.shape[0]:
            raise ValueError("Batch boyutları eşleşmiyor.")

        if (
            numerical.device != self.constant_logit.device
            or categorical.device != self.constant_logit.device
        ):
            raise ValueError("Model ve girdiler aynı cihazda olmalıdır.")

        return self.constant_logit.expand(numerical.shape[0])


class TabularLogisticRegression(nn.Module):
    """Sayısal özellikler ve one-hot kategorilerle lojistik regresyon.

    Tek kategorik sütun bekler.
    Çıktı olasılık değil, tek bir logittir.
    """

    def __init__(
        self,
        numerical_features: int = 2,
        category_count: int = 4,
    ) -> None:
        super().__init__()

        for name, value in (
            ("numerical_features", numerical_features),
            ("category_count", category_count),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} tam sayı olmalıdır.")

            if value <= 0:
                raise ValueError(f"{name} sıfırdan büyük olmalıdır.")

        self.numerical_features = numerical_features
        self.category_count = category_count
        self.linear = nn.Linear(
            numerical_features + category_count,
            1,
        )

    def forward(
        self,
        numerical: torch.Tensor,
        categorical: torch.Tensor,
    ) -> torch.Tensor:
        """Kategoriyi one-hot kodlayarak logit üret."""
        if numerical.ndim != 2 or categorical.ndim != 2:
            raise ValueError("Girdiler iki boyutlu olmalıdır.")

        if numerical.shape[1] != self.numerical_features:
            raise ValueError("Sayısal özellik sayısı eşleşmiyor.")

        if categorical.shape != (numerical.shape[0], 1):
            raise ValueError("Tek kategorik sütun ve eşit batch boyutu gerekli.")

        if numerical.dtype != torch.float32:
            raise TypeError("Sayısal girdiler float32 olmalıdır.")

        if categorical.dtype != torch.int64:
            raise TypeError("Kategorik girdiler int64 olmalıdır.")

        if (
            numerical.device != self.linear.weight.device
            or categorical.device != self.linear.weight.device
        ):
            raise ValueError("Model ve girdiler aynı cihazda olmalıdır.")

        if not torch.isfinite(numerical).all().item():
            raise ValueError("Sayısal girdiler sonlu olmalıdır.")

        categories = categorical[:, 0]

        if (
            (categories < 0) | (categories >= self.category_count)
        ).any().item():
            raise ValueError("Geçersiz kategori kimliği.")

        encoded = torch.nn.functional.one_hot(
            categories,
            num_classes=self.category_count,
        ).to(dtype=numerical.dtype)

        features = torch.cat([numerical, encoded], dim=1)
        return self.linear(features).squeeze(-1)