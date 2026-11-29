"""İkili sınıflandırma için eğitim ve değerlendirme döngüleri."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import nn

from core_engine.data_pipeline.dataset import TensorBatch


@dataclass(frozen=True)
class EpochMetrics:
    """Bir veri geçişinin kayıt sayısıyla ağırlıklandırılmış sonuçları."""

    loss: float
    accuracy: float
    samples: int


def run_epoch(
    model: nn.Module,
    batches: Iterable[TensorBatch],
    optimizer: torch.optim.Optimizer | None = None,
) -> EpochMetrics:
    """Bir eğitim veya değerlendirme geçişi çalıştır.

    optimizer verilirse eğitim yapılır.
    optimizer=None ise gradyan hesaplanmaz ve ağırlıklar güncellenmez.

    Batch'lerin sayısal özelliklerinin önceden hazırlanmış olması gerekir.
    Doğruluk için logit >= 0, yani olasılık >= 0.5 eşiği kullanılır.
    """
    training = optimizer is not None
    model.train(training)

    # Öğrenilebilir parametresi olmayan referans modellerde
    # cihaz bilgisini modelin buffer'larından alıyoruz.
    parameter = next(model.parameters(), None)
    buffer = next(model.buffers(), None)

    if parameter is not None:
        device = parameter.device
    elif buffer is not None:
        device = buffer.device
    else:
        device = torch.device("cpu")

    criterion = nn.BCEWithLogitsLoss(reduction="sum")

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.set_grad_enabled(training):
        for batch in batches:
            numerical = batch["numerical"].to(device)
            categorical = batch["categorical"].to(device)
            targets = batch["target"].to(device)

            if targets.ndim != 1 or targets.numel() == 0:
                raise ValueError("Hedefler boş olmayan tek boyutlu tensör olmalı.")

            if targets.dtype != torch.float32:
                raise TypeError("Hedefler float32 olmalıdır.")

            if not ((targets == 0) | (targets == 1)).all().item():
                raise ValueError("Hedefler yalnızca 0 veya 1 içermelidir.")

            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            logits = model(numerical, categorical)

            if logits.shape != targets.shape:
                raise ValueError("Model çıktısı ve hedef boyutları eşleşmiyor.")

            loss_sum = criterion(logits, targets)

            if not torch.isfinite(loss_sum).item():
                raise ValueError("Kayıp sonlu değil; işlem durduruldu.")

            sample_count = targets.numel()

            if optimizer is not None:
                # Gradyan için kayıt başına ortalama kayıp kullanılır.
                (loss_sum / sample_count).backward()
                optimizer.step()

            # Tur metrikleri bütün kayıtlar üzerinden hesaplanır.
            total_loss += loss_sum.detach().item()
            total_correct += (
                (logits.detach() >= 0) == (targets >= 0.5)
            ).sum().item()
            total_samples += sample_count

    if total_samples == 0:
        raise ValueError("Veri bölümünde işlenecek kayıt bulunamadı.")

    return EpochMetrics(
        loss=total_loss / total_samples,
        accuracy=total_correct / total_samples,
        samples=total_samples,
    )