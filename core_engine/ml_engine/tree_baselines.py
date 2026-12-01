"""Karsilastirma icin agac modelleri (Decision Tree, Random Forest).

Modeller yalnizca bellekte egitilir ve degerlendirilir. Pickle/joblib ile
kaydetme bilincli olarak yoktur: bu dosyalar acilirken kod calistirabilir.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from core_engine.data_pipeline.dataset import TensorBatch


def batches_to_arrays(
    batches: Iterable[TensorBatch],
    category_count: int = 4,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Parcalari (sayisal + one-hot kategori) matrisine ve hedef dizisine cevir."""
    features: list[NDArray[np.float64]] = []
    targets: list[NDArray[np.int64]] = []
    for batch in batches:
        numerical = batch["numerical"].numpy().astype(np.float64)
        categories = batch["categorical"].numpy().reshape(-1).astype(np.int64)
        if categories.size and (categories.min() < 0 or categories.max() >= category_count):
            raise ValueError("Kategori kimligi beklenen aralikta degil.")
        one_hot = np.eye(category_count, dtype=np.float64)[categories]
        features.append(np.hstack([numerical, one_hot]))
        targets.append(batch["target"].numpy().reshape(-1).astype(np.int64))
    if not features:
        raise ValueError("Veri parcasi yok.")
    return np.vstack(features), np.concatenate(targets)


def build_tree_models(seed: int = 42) -> dict[str, object]:
    """Tutucu ayarlarla agac modellerini olustur (asiri uyum riskini azaltir)."""
    return {
        "decision_tree": DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=50,
            random_state=seed,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=20,
            random_state=seed,
            n_jobs=1,
        ),
    }