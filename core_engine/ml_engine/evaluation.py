"""İkili sınıflandırma için parçalı değerlendirme."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import nn

from core_engine.data_pipeline.dataset import TensorBatch


@dataclass(frozen=True)
class BinaryMetrics:
    """0.5 olasılık eşiğinde ikili sınıflandırma sonuçları."""

    loss: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    true_positive: int
    true_negative: int
    false_positive: int
    false_negative: int
    samples: int


def _safe_divide(numerator: int, denominator: int) -> float:
    """Payda sıfırsa bu modülün politikası gereği 0 döndür."""
    return numerator / denominator if denominator else 0.0


def evaluate_binary(
    model: nn.Module,
    batches: Iterable[TensorBatch],
) -> BinaryMetrics:
    """Ağırlıkları değiştirmeden sınıflandırma metriklerini hesapla.

    Logit >= 0, pozitif tahmin kabul edilir.
    Bu, sigmoid(logit) >= 0.5 ile eşdeğerdir.

    Tanımsız precision/recall/F1 değerleri için 0 kullanılır.
    Karar eşiği bu fonksiyon içinde optimize edilmez.
    """
    parameter = next(model.parameters(), None)
    buffer = next(model.buffers(), None)

    if parameter is not None:
        device = parameter.device
    elif buffer is not None:
        device = buffer.device
    else:
        device = torch.device("cpu")

    previous_training_mode = model.training
    model.eval()

    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    total_loss = 0.0
    samples = 0
    tp = tn = fp = fn = 0

    try:
        with torch.inference_mode():
            for batch in batches:
                numerical = batch["numerical"].to(device)
                categorical = batch["categorical"].to(device)
                targets = batch["target"].to(device)

                if targets.ndim != 1 or targets.numel() == 0:
                    raise ValueError("Hedefler boş olmayan tek boyutlu veri olmalı.")

                if targets.dtype != torch.float32:
                    raise TypeError("Hedefler float32 olmalıdır.")

                if not ((targets == 0) | (targets == 1)).all().item():
                    raise ValueError("Hedefler yalnızca 0 veya 1 içermelidir.")

                logits = model(numerical, categorical)

                if logits.shape != targets.shape:
                    raise ValueError("Model çıktısı ve hedef boyutları eşleşmiyor.")

                if not torch.isfinite(logits).all().item():
                    raise ValueError("Model çıktıları sonlu olmalıdır.")

                loss = criterion(logits, targets)

                if not torch.isfinite(loss).item():
                    raise ValueError("Değerlendirme kaybı sonlu değil.")

                predicted = logits >= 0
                actual = targets == 1

                tp += int((predicted & actual).sum().item())
                tn += int((~predicted & ~actual).sum().item())
                fp += int((predicted & ~actual).sum().item())
                fn += int((~predicted & actual).sum().item())

                total_loss += loss.item()
                samples += targets.numel()
    finally:
        # Değerlendirme, çağıran kodun model modunu kalıcı değiştirmez.
        model.train(previous_training_mode)

    if samples == 0:
        raise ValueError("Değerlendirme verisi boş.")

    return BinaryMetrics(
        loss=total_loss / samples,
        accuracy=(tp + tn) / samples,
        precision=_safe_divide(tp, tp + fp),
        recall=_safe_divide(tp, tp + fn),
        f1=_safe_divide(2 * tp, 2 * tp + fp + fn),
        true_positive=tp,
        true_negative=tn,
        false_positive=fp,
        false_negative=fn,
        samples=samples,
    )