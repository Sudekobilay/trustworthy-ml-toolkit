"""Sayısal özellikler için parçalı Mahalanobis uzaklığı hesabı."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


class MahalanobisDetector:
    """Eğitim dağılımına göre kareli Mahalanobis uzaklığı üretir.

    Yalnızca sayısal özellikleri değerlendirir ve sabit sütun sırası bekler.
    Eşik seçmez veya otomatik engelleme yapmaz.
    Bellekte O(özellik_sayısı²) istatistik tutar.

    Büyük uzaklık, girdinin bu istatistiksel modele göre uzak olduğunu
    gösterir; kötü niyetli veya kesin hatalı olduğunu kanıtlamaz.
    """

    def __init__(self, regularization: float = 1e-6) -> None:
        if (
            isinstance(regularization, bool)
            or not isinstance(regularization, (int, float))
            or not np.isfinite(regularization)
            or regularization <= 0
        ):
            raise ValueError("regularization sonlu ve pozitif olmalıdır.")

        self.regularization = float(regularization)
        self._mean: NDArray[np.float64] | None = None
        self._cholesky: NDArray[np.float64] | None = None
        self.n_samples_seen_: int = 0

    @staticmethod
    def _validate(values: NDArray) -> NDArray[np.float64]:
        """İki boyutlu, sonlu sayısal veriyi doğrula."""
        array = np.asarray(values, dtype=np.float64)

        if array.ndim != 2 or array.shape[1] == 0:
            raise ValueError("Veri [kayıt, özellik] biçiminde olmalıdır.")

        if not np.isfinite(array).all():
            raise ValueError("Veri yalnızca sonlu değerler içermelidir.")

        return array

    def fit(self, batches: Iterable[NDArray]) -> MahalanobisDetector:
        """Eğitim parçalarından ortalama ve kovaryans öğren."""
        count = 0
        feature_count: int | None = None
        mean: NDArray[np.float64] | None = None
        scatter: NDArray[np.float64] | None = None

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
            centered = array - batch_mean
            batch_scatter = centered.T @ centered

            if mean is None:
                mean = batch_mean
                scatter = batch_scatter
                count = batch_count
                continue

            assert scatter is not None

            total = count + batch_count
            delta = batch_mean - mean

            scatter = (
                scatter
                + batch_scatter
                + np.outer(delta, delta) * count * batch_count / total
            )
            mean = mean + delta * batch_count / total
            count = total

        if count < 2 or mean is None or scatter is None:
            raise ValueError("En az iki eğitim kaydı gereklidir.")

        # Popülasyon kovaryansı: toplam merkezî çarpımlar / kayıt sayısı.
        covariance = scatter / count
        covariance = (covariance + covariance.T) / 2

        # Tekil kovaryans durumlarında sayısal kararlılık sağlar.
        covariance += self.regularization * np.eye(mean.size)

        if not np.isfinite(mean).all() or not np.isfinite(covariance).all():
            raise ValueError("İstatistik hesabında sayısal taşma oluştu.")

        # Matris tersini hesaplamak yerine Cholesky ayrışımını sakla.
        cholesky = np.linalg.cholesky(covariance)

        self._mean = mean
        self._cholesky = cholesky
        self.n_samples_seen_ = count

        return self

    def score_samples(self, values: NDArray) -> NDArray[np.float64]:
        """Her kayıt için kareli Mahalanobis uzaklığı döndür."""
        if self._mean is None or self._cholesky is None:
            raise RuntimeError("Önce fit çağrılmalıdır.")

        array = self._validate(values)

        if array.shape[1] != self._mean.size:
            raise ValueError("Özellik sayısı eğitim verisiyle eşleşmiyor.")

        centered = array - self._mean
        transformed = np.linalg.solve(self._cholesky, centered.T)
        scores = np.sum(transformed**2, axis=0)

        if not np.isfinite(scores).all():
            raise ValueError("Uzaklık hesabında sayısal taşma oluştu.")

        return scores

    def save(self, path: str | Path) -> Path:
        """Öğrenilmiş istatistikleri yeni bir JSON dosyasına kaydet.

        Mevcut dosyanın üzerine yazılmaz.
        Sütun sırası, bu dosyayı kullanan paket tarafından tanımlanmalıdır.
        """
        if self._mean is None or self._cholesky is None:
            raise RuntimeError("Önce fit çağrılmalıdır.")

        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "format_version": 1,
            "method": "squared_mahalanobis",
            "regularization": self.regularization,
            "n_samples_seen": self.n_samples_seen_,
            "mean": self._mean.tolist(),
            "cholesky": self._cholesky.tolist(),
        }

        with output.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")

        return output

    @classmethod
    def load(cls, path: str | Path) -> MahalanobisDetector:
        """Dosyadaki istatistikleri doğrulayarak yükle."""
        with Path(path).open(encoding="utf-8") as handle:
            payload = json.load(handle)

        required = {
            "format_version",
            "method",
            "regularization",
            "n_samples_seen",
            "mean",
            "cholesky",
        }

        if not isinstance(payload, dict) or set(payload) != required:
            raise ValueError("OOD dosyasının alanları geçersiz.")

        if (
            type(payload["format_version"]) is not int
            or payload["format_version"] != 1
            or payload["method"] != "squared_mahalanobis"
        ):
            raise ValueError("Desteklenmeyen OOD dosya biçimi.")

        samples = payload["n_samples_seen"]

        if type(samples) is not int or samples < 2:
            raise ValueError("Eğitim kayıt sayısı en az iki olmalıdır.")

        mean_data = payload["mean"]
        cholesky_data = payload["cholesky"]

        if not isinstance(mean_data, list) or not mean_data:
            raise ValueError("Ortalama boş olmayan bir liste olmalıdır.")

        if any(type(value) not in (int, float) for value in mean_data):
            raise ValueError("Ortalamalar sayısal olmalıdır.")

        dimensions = len(mean_data)

        if (
            not isinstance(cholesky_data, list)
            or len(cholesky_data) != dimensions
        ):
            raise ValueError("Cholesky matrisi boyutu geçersiz.")

        for row in cholesky_data:
            if (
                not isinstance(row, list)
                or len(row) != dimensions
                or any(type(value) not in (int, float) for value in row)
            ):
                raise ValueError("Cholesky matrisi kare ve sayısal olmalıdır.")

        mean = np.asarray(mean_data, dtype=np.float64)
        cholesky = np.asarray(cholesky_data, dtype=np.float64)

        if not np.isfinite(mean).all() or not np.isfinite(cholesky).all():
            raise ValueError("OOD istatistikleri sonlu olmalıdır.")

        if not np.array_equal(cholesky, np.tril(cholesky)):
            raise ValueError("Cholesky matrisi alt üçgensel olmalıdır.")

        if (np.diag(cholesky) <= 0).any():
            raise ValueError("Cholesky köşegen değerleri pozitif olmalıdır.")

        detector = cls(regularization=payload["regularization"])
        detector._mean = mean
        detector._cholesky = cholesky
        detector.n_samples_seen_ = samples

        return detector