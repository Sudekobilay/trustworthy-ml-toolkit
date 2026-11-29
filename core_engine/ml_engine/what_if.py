"""What-if analizi: tek bir özellik değişseydi tahmin nasıl değişirdi?

Bu bir karşı-olgusal (counterfactual) model sorgusudur: modelin davranışını
gösterir, gerçek dünyada o değişikliğin sonucu doğuracağını kanıtlamaz.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

PredictFn = Callable[[NDArray[np.float64], NDArray[np.int64]], NDArray]


@dataclass(frozen=True)
class WhatIfPoint:
    value: float
    probability: float
    change: float  # olasılık - orijinal olasılık


@dataclass(frozen=True)
class WhatIfResult:
    feature: str
    original_value: float
    original_probability: float
    points: list[WhatIfPoint]


def what_if(
    predict: PredictFn,
    numerical: Sequence[float],
    category: int,
    feature_names: Sequence[str],
    category_name: str,
    feature: str,
    values: Sequence[float],
) -> WhatIfResult:
    """Bir özelliği verilen değerlere ayarlayıp her biri için tahmin al.

    Diğer bütün özellikler sabit tutulur. Tüm sorgular tek çağrıda yapılır.
    """
    if not values:
        raise ValueError("En az bir deneme değeri gerekli.")
    names = list(feature_names)
    base = np.asarray(numerical, dtype=np.float64)
    if base.shape != (len(names),) or not np.isfinite(base).all():
        raise ValueError("Sayısal girdi özellik sayısıyla eşleşmeli ve sonlu olmalı.")
    trial = np.asarray(values, dtype=np.float64)
    if not np.isfinite(trial).all():
        raise ValueError("Deneme değerleri sonlu olmalı.")

    if feature == category_name:
        original_value = float(category)
        if not np.all(trial == np.round(trial)):
            raise ValueError("Kategori değerleri tam sayı olmalı.")
        rows = np.repeat(base[None, :], len(trial) + 1, axis=0)
        categories = np.concatenate([[category], trial.astype(np.int64)])
    elif feature in names:
        index = names.index(feature)
        original_value = float(base[index])
        rows = np.repeat(base[None, :], len(trial) + 1, axis=0)
        rows[1:, index] = trial
        categories = np.full(len(trial) + 1, category, dtype=np.int64)
    else:
        raise ValueError(f"Bilinmeyen özellik: {feature}")

    probabilities = np.asarray(
        predict(rows, categories.reshape(-1, 1).astype(np.int64)), dtype=np.float64
    ).reshape(-1)
    original = float(probabilities[0])
    return WhatIfResult(
        feature=feature,
        original_value=original_value,
        original_probability=original,
        points=[
            WhatIfPoint(
                value=float(v), probability=float(p), change=float(p) - original
            )
            for v, p in zip(trial, probabilities[1:], strict=True)
        ],
    )
