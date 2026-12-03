"""Doğrulanmış yerel MLP paketinden tahmin üretimi."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.imputation import validate_imputation
from core_engine.ml_engine.lineage import lineage_summary


class TabularPredictor:
    """Ön işleme ve modeli tek bir tahmin akışında kullanır.

    Sayısal girdiler ham değerler olmalıdır; önceden
    standartlaştırılmış değerler verilmemelidir.

    Bu sürüm CPU üzerinde çalışır ve yalnızca MLP paketlerini destekler.
    Olasılıklar henüz kalibrasyon işleminden geçirilmemiştir.
    """

    def __init__(self, run_directory: str | Path) -> None:
        artifacts = load_verified_artifacts(run_directory)

        self._model = artifacts.model
        self._scaler = artifacts.scaler
        self._feature_names = tuple(artifacts.report["feature_names"])
        # Şemayla eğitilmiş modellerde girdi sözleşmesi; eski modellerde None.
        self.schema = artifacts.schema
        # Training-time imputation values; None for runs without the record
        # (missing request values are then rejected, as before).
        self.imputation = validate_imputation(
            artifacts.report.get("imputation"), artifacts.schema
        )
        # Veri soy kaydı özeti; eski modellerde None.
        self.lineage = lineage_summary(artifacts.report)
        self._model_type = artifacts.report["model_type"]
        self._parameter_count = sum(
            parameter.numel() for parameter in self._model.parameters()
        )

    def predict_proba(
        self,
        numerical: NDArray,
        categorical: NDArray,
        feature_names: Sequence[str],
    ) -> NDArray[np.float32]:
        """Her kayıt için pozitif sınıf olasılığı döndür.

        numerical: [kayıt, sayısal özellik]
        categorical: [kayıt, kategorik özellik]

        Özellik isimleri verilen sayısal sütunların sırasını belirtir.
        """
        if isinstance(feature_names, (str, bytes)):
            raise ValueError("Özellik isimleri liste veya tuple olmalıdır.")

        if tuple(feature_names) != self._feature_names:
            raise ValueError("Sayısal özellik isimleri veya sırası eşleşmiyor.")

        raw_numerical = np.asarray(numerical)
        raw_categorical = np.asarray(categorical)

        if raw_numerical.ndim != 2 or raw_categorical.ndim != 2:
            raise ValueError("Girdiler iki boyutlu olmalıdır.")

        if raw_numerical.shape[0] == 0:
            raise ValueError("En az bir tahmin kaydı gereklidir.")

        if raw_numerical.shape[0] != raw_categorical.shape[0]:
            raise ValueError("Sayısal ve kategorik kayıt sayıları eşleşmiyor.")

        if raw_numerical.dtype.kind not in "iuf":
            raise TypeError("Sayısal özellikler sayısal veri içermelidir.")

        if raw_categorical.dtype.kind not in "iu":
            raise TypeError("Kategori kimlikleri tam sayı olmalıdır.")

        # uint64 gibi türlerde int64'e dönüşüm sırasında taşmayı önle.
        if (
            (raw_categorical < 0).any()
            or (raw_categorical > np.iinfo(np.int64).max).any()
        ):
            raise ValueError("Kategori kimlikleri geçerli int64 aralığında olmalı.")

        prepared = self._scaler.transform(raw_numerical)
        categories = raw_categorical.astype(np.int64, copy=True)

        with torch.inference_mode():
            logits = self._model(
                torch.from_numpy(prepared),
                torch.from_numpy(categories),
            )

            if not torch.isfinite(logits).all().item():
                raise ValueError("Model sonlu olmayan çıktı üretti.")

            probabilities = torch.sigmoid(logits)

        return probabilities.numpy().copy()

    def describe(self) -> dict[str, object]:
        """Dosya yollarını veya ağırlıkları paylaşmadan model bilgisini ver."""
        return {
            "model_type": self._model_type,
            "numerical_features": list(self._feature_names),
            "categorical_cardinalities": list(
                self._model.categorical_cardinalities
            ),
            "parameter_count": self._parameter_count,
            "output": "positive_class_probability",
            "calibrated": False,
        }