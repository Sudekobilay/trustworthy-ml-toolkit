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

from core_engine.ml_engine.shapley import (
    MAX_FEATURES,
    exact_shapley,
    permutation_shapley,
)

EXACT_METHOD = "exact_shapley_interventional"
SAMPLED_METHOD = "permutation_shapley_interventional"
DEFAULT_PERMUTATIONS = 64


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
    method: str = EXACT_METHOD
    # Only for the sampled method: number of feature orders used.
    permutations: int | None = None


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


def explain_record(
    model: ProbabilityModel,
    numerical_names: Sequence[str],
    category_names: Sequence[str],
    numerical: NDArray,
    categorical: Sequence[int],
    background_numerical: NDArray,
    background_categorical: NDArray,
    permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = 0,
) -> Explanation:
    """Explain one record over its ORIGINAL features (any number of
    categorical columns; each categorical column is one player, never split
    into codes or embedding dimensions).

    Up to ``MAX_FEATURES`` players the exact Shapley value is computed
    (identical to :func:`explain_tabular` for one categorical column);
    beyond that a seeded permutation estimate is used and
    ``method``/``permutations`` say so.
    """
    names = list(numerical_names)
    cat_names = list(category_names)
    values = np.asarray(numerical, dtype=np.float64)
    codes = np.asarray(categorical)
    bg_numerical = np.asarray(background_numerical, dtype=np.float64)
    bg_categorical = np.asarray(background_categorical)
    if bg_categorical.ndim == 1:
        bg_categorical = bg_categorical[:, None]
    k = len(cat_names)

    if values.shape != (len(names),) or codes.shape != (k,):
        raise ValueError("Değer sayısı özellik adlarıyla eşleşmeli.")
    if bg_numerical.ndim != 2 or bg_numerical.shape[1] != len(names):
        raise ValueError("Arka plan sayısal verisi (m, d) biçiminde olmalı.")
    if bg_categorical.shape != (bg_numerical.shape[0], k):
        raise ValueError("Arka plan kategori verisi (m, k) biçiminde olmalı.")
    if codes.dtype.kind not in "iu" or bg_categorical.dtype.kind not in "iu":
        raise TypeError("Kategori kimlikleri tam sayı olmalıdır.")

    d = len(names)

    def predict(rows: NDArray[np.float64]) -> NDArray[np.float64]:
        categories = rows[:, d:].astype(np.int64)
        output = model.predict_proba(rows[:, :d], categories, feature_names=names)
        return np.asarray(output, dtype=np.float64).reshape(-1)

    record = np.concatenate([values, codes.astype(np.float64)])
    background = np.column_stack(
        [bg_numerical, bg_categorical.astype(np.float64)]
    )
    if record.size <= MAX_FEATURES:
        contributions, base = exact_shapley(predict, record, background)
        method, used = EXACT_METHOD, None
    else:
        contributions, base = permutation_shapley(
            predict, record, background, permutations=permutations, seed=seed
        )
        method, used = SAMPLED_METHOD, permutations
    prediction = float(predict(record[None, :])[0])
    return Explanation(
        prediction=prediction,
        base_value=base,
        contributions=dict(
            zip([*names, *cat_names], map(float, contributions), strict=True)
        ),
        method=method,
        permutations=used,
    )
