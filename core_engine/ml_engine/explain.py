"""Tablo modeli tahminlerini tam Shapley değerleriyle açıklama.

Sayısal özellikler ve kategori kimliği tek bir sütun dizisinde birleştirilir;
kategori bir bütün olarak tek özellik sayılır. Model, olasılık ölçeğinde
açıklanır: katkılar toplandığında "bu tahmin - ortalama tahmin" elde edilir.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from core_engine.ml_engine.shapley import exact_shapley


class ProbabilityModel(Protocol):
    def predict_proba(
        self,
        numerical: NDArray,
        categorical: NDArray,
        feature_names: Sequence[str],
    ) -> NDArray: ...


@dataclass(frozen=True)
class Explanation:
    """Tek tahminin açıklaması."""

    prediction: float
    base_value: float
    contributions: dict[str, float]


def explain_tabular(
    model: ProbabilityModel,
    numerical_names: Sequence[str],
    category_name: str,
    numerical: NDArray,
    category: int,
    background_numerical: NDArray,
    background_categories: NDArray,
) -> Explanation:
    """Bir kaydın tahminini özelliklere bölüştür.

    Arka plan train verisinden alınmalıdır; test verisi kullanılmamalıdır.
    """
    names = list(numerical_names)
    values = np.asarray(numerical, dtype=np.float64)
    bg_numerical = np.asarray(background_numerical, dtype=np.float64)
    bg_categories = np.asarray(background_categories)

    if values.shape != (len(names),):
        raise ValueError("Sayısal değer sayısı özellik adlarıyla eşleşmeli.")

    if bg_numerical.ndim != 2 or bg_numerical.shape[1] != len(names):
        raise ValueError("Arka plan sayısal verisi (m, d) biçiminde olmalı.")

    if bg_categories.shape != (bg_numerical.shape[0],):
        raise ValueError("Arka plan kategori sayısı kayıt sayısıyla eşleşmeli.")

    if type(category) is not int or bg_categories.dtype.kind not in "iu":
        raise TypeError("Kategori kimlikleri tam sayı olmalıdır.")

    def predict(rows: NDArray[np.float64]) -> NDArray[np.float64]:
        # Son sütun kategori; karıştırma yalnızca gerçek tam sayıları taşır.
        categories = rows[:, -1].astype(np.int64)[:, None]
        output = model.predict_proba(rows[:, :-1], categories, feature_names=names)
        return np.asarray(output, dtype=np.float64).reshape(-1)

    record = np.append(values, float(category))
    background = np.column_stack([bg_numerical, bg_categories.astype(np.float64)])

    contributions, base = exact_shapley(predict, record, background)
    prediction = float(predict(record[None, :])[0])

    return Explanation(
        prediction=prediction,
        base_value=base,
        contributions=dict(
            zip([*names, category_name], map(float, contributions), strict=True)
        ),
    )
