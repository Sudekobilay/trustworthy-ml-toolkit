"""Parçalı veriler için sayısal standartlaştırma."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


class StreamingStandardizer:
    """Ortalama ve varyansı parçalar üzerinden öğrenir.

    Varyans için popülasyon tanımı kullanılır: toplam kare fark / N.

    Sabit özelliklerin ölçeği 1 yapılır; böylece sıfıra bölme önlenir.
    Sütunların sırası fit ve transform sırasında aynı olmalıdır.
    """

    def __init__(self) -> None:
        self._mean: NDArray[np.float64] | None = None
        self._scale: NDArray[np.float64] | None = None
        self.n_samples_seen_: int = 0

    @property
    def mean_(self) -> NDArray[np.float64]:
        """Öğrenilen ortalamaların bağımsız bir kopyasını döndür."""
        if self._mean is None:
            raise RuntimeError("Önce fit çağrılmalıdır.")
        return self._mean.copy()

    @property
    def scale_(self) -> NDArray[np.float64]:
        """Öğrenilen ölçeklerin bağımsız bir kopyasını döndür."""
        if self._scale is None:
            raise RuntimeError("Önce fit çağrılmalıdır.")
        return self._scale.copy()

    @staticmethod
    def _validate(values: NDArray) -> NDArray[np.float64]:
        """İki boyutlu ve sonlu sayısal veri bekle."""
        array = np.asarray(values, dtype=np.float64)

        if array.ndim != 2 or array.shape[1] == 0:
            raise ValueError("Veri [kayıt, özellik] biçiminde olmalıdır.")

        if not np.isfinite(array).all():
            raise ValueError("Veride NaN veya sonsuz değer bulunamaz.")

        return array

    def fit(self, batches: Iterable[NDArray]) -> StreamingStandardizer:
        """İstatistikleri verilen parçalardan öğren.

        Her başarılı fit önceki istatistiklerin yerini alır.
        Hata oluşursa daha önce öğrenilmiş durum korunur.
        """
        count = 0
        mean: NDArray[np.float64] | None = None
        squared_deviations: NDArray[np.float64] | None = None
        feature_count: int | None = None

        for values in batches:
            array = self._validate(values)

            if feature_count is None:
                feature_count = array.shape[1]
            elif array.shape[1] != feature_count:
                raise ValueError("Parçaların özellik sayıları eşleşmiyor.")

            batch_count = array.shape[0]
            if batch_count == 0:
                continue

            batch_mean = array.mean(axis=0)
            batch_squared_deviations = (
                (array - batch_mean) ** 2
            ).sum(axis=0)

            if mean is None:
                count = batch_count
                mean = batch_mean
                squared_deviations = batch_squared_deviations
                continue

            # Parçaların ortalama ve kare farklarını kararlı biçimde birleştir.
            assert squared_deviations is not None
            total = count + batch_count
            delta = batch_mean - mean

            squared_deviations = (
                squared_deviations
                + batch_squared_deviations
                + delta**2 * count * batch_count / total
            )
            mean = mean + delta * batch_count / total
            count = total

        if count == 0 or mean is None or squared_deviations is None:
            raise ValueError("İstatistik öğrenmek için en az bir kayıt gerekli.")

        variance = np.maximum(squared_deviations / count, 0.0)
        scale = np.sqrt(variance)
        scale = np.where(scale == 0.0, 1.0, scale)

        if not np.isfinite(mean).all() or not np.isfinite(scale).all():
            raise ValueError("İstatistik hesabında sayısal taşma oluştu.")

        self._mean = mean
        self._scale = scale
        self.n_samples_seen_ = count
        return self

    def transform(self, values: NDArray) -> NDArray[np.float32]:
        """Öğrenilen istatistiklerle veriyi dönüştür; girdiyi değiştirme."""
        if self._mean is None or self._scale is None:
            raise RuntimeError("Önce fit çağrılmalıdır.")

        array = self._validate(values)

        if array.shape[1] != self._mean.size:
            raise ValueError("Özellik sayısı eğitim verisiyle eşleşmiyor.")

        result = ((array - self._mean) / self._scale).astype(np.float32)

        if not np.isfinite(result).all():
            raise ValueError("Dönüştürülmüş değerler float32 aralığını aşıyor.")

       
        return result
    
    @staticmethod
    def _validate_feature_names(names: Sequence[str]) -> list[str]:
        """Özellik adlarının boş olmayan ve benzersiz metinler olmasını iste."""
        if isinstance(names, (str, bytes)):
            raise ValueError("Özellik adları bir liste veya tuple olmalıdır.")

        result = list(names)

        if not result or any(
            not isinstance(name, str) or not name.strip()
            for name in result
        ):
            raise ValueError("Özellik adları boş olmayan metinler olmalıdır.")

        if len(result) != len(set(result)):
            raise ValueError("Özellik adları benzersiz olmalıdır.")

        return result

    def save(
        self,
        path: str | Path,
        feature_names: Sequence[str],
    ) -> Path:
        """Öğrenilen istatistikleri sürümlü JSON dosyasına kaydet.

        Tamamlanmış geçici dosya hedefe taşınır.
        Hedef dosya varsa başarılı yazımdan sonra değiştirilir.
        """
        # Bu özellikler, fit yapılmamışsa anlaşılır hata verir.
        mean = self.mean_
        scale = self.scale_
        names = self._validate_feature_names(feature_names)

        if len(names) != mean.size:
            raise ValueError("Özellik adları ile istatistik sayısı eşleşmiyor.")

        payload = {
            "format_version": 1,
            "transform_type": "standard_scaler",
            "feature_names": names,
            "n_samples_seen": self.n_samples_seen_,
            "mean": mean.tolist(),
            "scale": scale.tolist(),
        }

        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)

        temporary_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=output.parent,
                prefix=f".{output.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
                json.dump(
                    payload,
                    handle,
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                )
                handle.write("\n")

            os.replace(temporary_path, output)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

        return output

    @classmethod
    def load(
        cls,
        path: str | Path,
        expected_feature_names: Sequence[str],
    ) -> StreamingStandardizer:
        """Dosyayı ve beklenen sütun sırasını doğrulayarak yükle."""
        expected_names = cls._validate_feature_names(expected_feature_names)

        with Path(path).open(encoding="utf-8") as handle:
            payload = json.load(handle)

        required_fields = {
            "format_version",
            "transform_type",
            "feature_names",
            "n_samples_seen",
            "mean",
            "scale",
        }

        if not isinstance(payload, dict) or set(payload) != required_fields:
            raise ValueError("Standartlaştırma dosyasının alanları geçersiz.")

        if type(payload["format_version"]) is not int:
            raise ValueError("Dosya biçimi sürümü tam sayı olmalıdır.")

        if payload["format_version"] != 1:
            raise ValueError("Desteklenmeyen dosya biçimi sürümü.")

        if payload["transform_type"] != "standard_scaler":
            raise ValueError("Desteklenmeyen dönüşüm türü.")

        if not isinstance(payload["feature_names"], list):
            raise ValueError("Dosyadaki özellik adları liste olmalıdır.")

        saved_names = cls._validate_feature_names(payload["feature_names"])

        if saved_names != expected_names:
            raise ValueError("Özellik adları veya sütun sırası eşleşmiyor.")

        sample_count = payload["n_samples_seen"]

        if type(sample_count) is not int or sample_count <= 0:
            raise ValueError("Öğrenilen kayıt sayısı pozitif tam sayı olmalıdır.")

        for field in ("mean", "scale"):
            values = payload[field]

            if not isinstance(values, list) or len(values) != len(saved_names):
                raise ValueError(f"{field} boyutu özelliklerle eşleşmiyor.")

            if any(type(value) not in (int, float) for value in values):
                raise ValueError(f"{field} yalnızca sayısal değer içermelidir.")

        mean = np.asarray(payload["mean"], dtype=np.float64)
        scale = np.asarray(payload["scale"], dtype=np.float64)

        if not np.isfinite(mean).all():
            raise ValueError("Ortalamalar sonlu olmalıdır.")

        if not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Ölçekler sonlu ve sıfırdan büyük olmalıdır.")

        scaler = cls()
        scaler._mean = mean
        scaler._scale = scale
        scaler.n_samples_seen_ = sample_count
        return scaler