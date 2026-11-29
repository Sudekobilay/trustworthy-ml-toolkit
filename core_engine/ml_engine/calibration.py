"""İkili sınıflandırma olasılıkları için sıcaklık ölçekleme (temperature scaling).

Model ham bir skor (logit) üretir; sigmoid bunu olasılığa çevirir.
Eğitilmiş ağlar çoğu zaman aşırı emin olur: "%95" dediği tahminlerin
gerçekte daha azı doğru çıkar. Sıcaklık ölçekleme tek bir sayı (T) öğrenir
ve olasılığı sigmoid(logit / T) olarak hesaplar.

- T > 1 olasılıkları 0.5'e yaklaştırır (aşırı güveni azaltır).
- T > 0 olduğu için logit'in işareti değişmez; 0.5 eşiğindeki
  sınıf kararları ve sıralama aynen korunur. Sadece güven düzeyi düzelir.

T, test verisiyle DEĞİL, validation verisiyle öğrenilmelidir.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

FORMAT_VERSION = 1
# log(T) bu aralıkta aranır: T yaklaşık 0.01 ile 100 arası.
_LOG_T_BOUNDS = (math.log(0.01), math.log(100.0))


def _validate_logits(logits: NDArray) -> NDArray[np.float64]:
    values = np.asarray(logits, dtype=np.float64)

    if values.ndim != 1 or values.size == 0:
        raise ValueError("Logit'ler boş olmayan tek boyutlu veri olmalıdır.")

    if not np.isfinite(values).all():
        raise ValueError("Logit'ler sonlu sayılar olmalıdır.")

    return values


def _validate_targets(targets: NDArray, expected_size: int) -> NDArray[np.float64]:
    values = np.asarray(targets, dtype=np.float64)

    if values.shape != (expected_size,):
        raise ValueError("Hedef sayısı logit sayısıyla eşleşmeli.")

    if not np.isin(values, (0.0, 1.0)).all():
        raise ValueError("Hedefler yalnızca 0 veya 1 olmalıdır.")

    return values


def _sigmoid(values: NDArray[np.float64]) -> NDArray[np.float64]:
    # Büyük negatif değerlerde taşmayı önleyen kararlı biçim.
    return np.where(
        values >= 0,
        1.0 / (1.0 + np.exp(-np.abs(values))),
        np.exp(-np.abs(values)) / (1.0 + np.exp(-np.abs(values))),
    )


def _mean_log_loss(
    logits: NDArray[np.float64],
    targets: NDArray[np.float64],
    temperature: float,
) -> float:
    """Ortalama ikili çapraz entropi (log loss); kararlı hesap."""
    scaled = logits / temperature
    # log(1 + exp(-|z|)) + max(z, 0) - y*z
    losses = np.logaddexp(0.0, scaled) - targets * scaled
    return float(losses.mean())


@dataclass(frozen=True)
class TemperatureScaler:
    """Öğrenilmiş sıcaklık ve öğrenildiği veri miktarı."""

    temperature: float
    calibration_samples: int

    def __post_init__(self) -> None:
        if (
            type(self.temperature) is not float
            or not math.isfinite(self.temperature)
            or self.temperature <= 0
        ):
            raise ValueError("Sıcaklık sonlu ve pozitif bir float olmalıdır.")

        if type(self.calibration_samples) is not int or self.calibration_samples <= 0:
            raise ValueError("Kalibrasyon kayıt sayısı pozitif tam sayı olmalıdır.")

    @classmethod
    def fit(
        cls,
        logits: NDArray,
        targets: NDArray,
        iterations: int = 100,
    ) -> TemperatureScaler:
        """Log loss'u en aza indiren T'yi altın oran aramasıyla bul.

        Tek parametreli ve dışbükey bir problem olduğu için ek kütüphane
        gerekmez; arama log(T) üzerinde yapılır.
        """
        values = _validate_logits(logits)
        labels = _validate_targets(targets, values.size)

        if labels.min() == labels.max():
            raise ValueError("Kalibrasyon verisinde iki sınıf da bulunmalıdır.")

        ratio = (math.sqrt(5) - 1) / 2
        low, high = _LOG_T_BOUNDS
        left = high - ratio * (high - low)
        right = low + ratio * (high - low)
        left_loss = _mean_log_loss(values, labels, math.exp(left))
        right_loss = _mean_log_loss(values, labels, math.exp(right))

        for _ in range(iterations):
            if left_loss < right_loss:
                high, right, right_loss = right, left, left_loss
                left = high - ratio * (high - low)
                left_loss = _mean_log_loss(values, labels, math.exp(left))
            else:
                low, left, left_loss = left, right, right_loss
                right = low + ratio * (high - low)
                right_loss = _mean_log_loss(values, labels, math.exp(right))

        return cls(
            temperature=float(math.exp((low + high) / 2)),
            calibration_samples=int(values.size),
        )

    def predict_proba(self, logits: NDArray) -> NDArray[np.float64]:
        """Kalibre edilmiş olasılıkları döndür."""
        return _sigmoid(_validate_logits(logits) / self.temperature)

    def save(self, path: str | Path) -> None:
        record = {
            "format_version": FORMAT_VERSION,
            "method": "temperature_scaling",
            "temperature": self.temperature,
            "calibration_samples": self.calibration_samples,
        }
        Path(path).write_text(json.dumps(record, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> TemperatureScaler:
        record = json.loads(Path(path).read_text(encoding="utf-8"))

        if not isinstance(record, dict) or set(record) != {
            "format_version",
            "method",
            "temperature",
            "calibration_samples",
        }:
            raise ValueError("Kalibrasyon dosyasının alanları geçersiz.")

        if record["format_version"] != FORMAT_VERSION:
            raise ValueError("Desteklenmeyen kalibrasyon biçim sürümü.")

        if record["method"] != "temperature_scaling":
            raise ValueError("Desteklenmeyen kalibrasyon yöntemi.")

        temperature = record["temperature"]
        if type(temperature) is int:
            temperature = float(temperature)

        return cls(
            temperature=temperature,
            calibration_samples=record["calibration_samples"],
        )


def brier_score(probabilities: NDArray, targets: NDArray) -> float:
    """Olasılık ile gerçek sonuç arasındaki ortalama kare fark (küçük = iyi)."""
    values = np.asarray(probabilities, dtype=np.float64)
    labels = _validate_targets(targets, values.size)

    if values.ndim != 1 or not ((values >= 0) & (values <= 1)).all():
        raise ValueError("Olasılıklar tek boyutlu ve 0–1 arasında olmalıdır.")

    return float(np.mean((values - labels) ** 2))


def expected_calibration_error(
    probabilities: NDArray,
    targets: NDArray,
    bins: int = 10,
) -> float:
    """Beklenen kalibrasyon hatası (ECE, küçük = iyi).

    Tahminler olasılığa göre eşit genişlikte kutulara ayrılır. Her kutuda
    "ortalama tahmin edilen olasılık" ile "gerçekte 1 olma oranı" arasındaki
    fark, kutudaki kayıt sayısıyla ağırlıklandırılarak toplanır.
    """
    values = np.asarray(probabilities, dtype=np.float64)
    labels = _validate_targets(targets, values.size)

    if values.ndim != 1 or not ((values >= 0) & (values <= 1)).all():
        raise ValueError("Olasılıklar tek boyutlu ve 0–1 arasında olmalıdır.")

    if type(bins) is not int or bins <= 0:
        raise ValueError("Kutu sayısı pozitif tam sayı olmalıdır.")

    # 1.0 olasılığı son kutuya düşsün.
    indices = np.minimum((values * bins).astype(int), bins - 1)
    error = 0.0

    for index in range(bins):
        mask = indices == index
        if mask.any():
            gap = abs(values[mask].mean() - labels[mask].mean())
            error += gap * mask.sum() / values.size

    return float(error)
