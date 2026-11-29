"""Kayıt kimliğine dayalı, tekrarlanabilir veri ayrımı."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Literal

SplitName = Literal["train", "validation", "test"]


@dataclass(frozen=True)
class SplitConfig:
    """Veri ayrım oranları ve rastgelelik ayarı."""

    train_ratio: float = 0.70
    validation_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42

    def __post_init__(self) -> None:
        ratios = (
            self.train_ratio,
            self.validation_ratio,
            self.test_ratio,
        )

        for ratio in ratios:
            if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
                raise TypeError("Ayrım oranları sayı olmalıdır.")

            if not math.isfinite(ratio) or not 0 < ratio < 1:
                raise ValueError(
                    "Her ayrım oranı 0 ile 1 arasında olmalıdır."
                )

        if not math.isclose(sum(ratios), 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("Ayrım oranlarının toplamı 1 olmalıdır.")

        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed tam sayı olmalıdır.")

        if self.seed < 0:
            raise ValueError("seed negatif olamaz.")


class RecordSplitter:
    """Bir kaydı kimliğine göre tek bir veri bölümüne atar.

    Python'ın yerleşik hash() fonksiyonu yerine SHA-256 kullanılır.
    Böylece süreçler arasında kararlı bir sonuç elde edilir.

    Bu sınıf güvenlik veya anonimleştirme amacı taşımaz.
    """

    def __init__(self, config: SplitConfig | None = None) -> None:
        self.config = config if config is not None else SplitConfig()

    def assign(self, record_id: int) -> SplitName:
        """Negatif olmayan bir kayıt kimliğinin bölümünü belirle."""
        if isinstance(record_id, bool) or not isinstance(record_id, int):
            raise TypeError("record_id Python int türünde olmalıdır.")

        if record_id < 0:
            raise ValueError("record_id negatif olamaz.")

        # Sabit sürüm etiketi, algoritmanın ileride değiştirilmesi
        # durumunda mevcut davranışı tanımlamamıza yardımcı olur.
        payload = (
            f"record-split-v1:{self.config.seed}:{record_id}"
        ).encode("utf-8")

        digest = hashlib.sha256(payload).digest()

        # İlk 64 biti kullanarak [0, 2**64) aralığında sayı üret.
        value = int.from_bytes(digest[:8], byteorder="big")
        scale = 1 << 64

        train_boundary = int(self.config.train_ratio * scale)
        validation_boundary = int(
            (self.config.train_ratio + self.config.validation_ratio) * scale
        )

        if value < train_boundary:
            return "train"

        if value < validation_boundary:
            return "validation"

        return "test"