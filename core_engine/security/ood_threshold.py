"""OOD uzaklık skorları için ampirik yüzdelik eşiği."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class QuantileOODThreshold:
    """Eşik üzerindeki uzaklıkları işaretler.

    target_tail_fraction, eşik ayarlama verisindeki hedef üst kuyruk
    oranıdır. Gelecekte aynı işaretleme oranını garanti etmez.
    """

    threshold: float
    target_tail_fraction: float
    calibration_samples: int

    @staticmethod
    def _validate_scores(scores: NDArray) -> NDArray[np.float64]:
        values = np.asarray(scores, dtype=np.float64)

        if values.ndim != 1 or values.size == 0:
            raise ValueError("Skorlar boş olmayan tek boyutlu veri olmalıdır.")

        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Uzaklık skorları sonlu ve negatif olmayan sayılar olmalı.")

        return values

    @classmethod
    def from_scores(
        cls,
        scores: NDArray,
        target_tail_fraction: float = 0.01,
    ) -> QuantileOODThreshold:
        """Verilen skorların üst kuyruğundan bir eşik belirle."""
        if (
            isinstance(target_tail_fraction, bool)
            or not isinstance(target_tail_fraction, (int, float))
            or not np.isfinite(target_tail_fraction)
            or not 0 < target_tail_fraction < 1
        ):
            raise ValueError("Üst kuyruk oranı 0 ile 1 arasında olmalıdır.")

        values = cls._validate_scores(scores)

        threshold = float(
            np.quantile(
                values,
                1.0 - target_tail_fraction,
                method="higher",
            )
        )

        return cls(
            threshold=threshold,
            target_tail_fraction=float(target_tail_fraction),
            calibration_samples=values.size,
        )

    def flag(self, scores: NDArray) -> NDArray[np.bool_]:
        """Eşiğe eşit skorları kabul et; yalnızca üzerini işaretle."""
        values = self._validate_scores(scores)
        return values > self.threshold