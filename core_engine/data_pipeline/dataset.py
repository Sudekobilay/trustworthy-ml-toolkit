"""Sentetik Parquet verisini seçilen veri bölümüyle PyTorch'a aktarır."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TypedDict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset, get_worker_info

from core_engine.data_pipeline.parquet_builder import SYNTHETIC_SCHEMA
from core_engine.data_pipeline.splitting import (
    RecordSplitter,
    SplitConfig,
    SplitName,
)


class TensorBatch(TypedDict):
    """Bir eğitim veya değerlendirme parçasının alanları."""

    record_id: torch.Tensor
    numerical: torch.Tensor
    categorical: torch.Tensor
    target: torch.Tensor


class SyntheticParquetDataset(IterableDataset[TensorBatch]):
    """Parquet dosyasını, isteğe bağlı veri ayrımıyla batch olarak okur.

    split=None bütün kayıtları döndürür.
    split="train", "validation" veya "test" ilgili kayıtları seçer.

    Row group'lar DataLoader worker'ları arasında paylaşılır.
    Bu sürüm shuffle veya dağıtık eğitim rank paylaşımı uygulamaz.

    Filtreleme sonrası batch boyutu küçülebilir. batch_size,
    okunan ham parçanın en yüksek kayıt sayısını belirtir.
    """

    def __init__(
        self,
        parquet_path: str | Path,
        batch_size: int = 1024,
        split: SplitName | None = None,
        split_config: SplitConfig | None = None,
    ) -> None:
        super().__init__()

        self.parquet_path = Path(parquet_path)
        self.batch_size = batch_size
        self.split = split
        self.splitter = RecordSplitter(split_config)

        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size tam sayı olmalıdır.")

        if batch_size <= 0:
            raise ValueError("batch_size sıfırdan büyük olmalıdır.")

        if split is not None and split not in ("train", "validation", "test"):
            raise ValueError(
                "split; train, validation, test veya None olmalıdır."
            )

        if not self.parquet_path.is_file():
            raise FileNotFoundError(
                f"Parquet dosyası bulunamadı: {self.parquet_path}"
            )

        with pq.ParquetFile(self.parquet_path) as parquet_file:
            if not parquet_file.schema_arrow.equals(
                SYNTHETIC_SCHEMA,
                check_metadata=False,
            ):
                raise ValueError(
                    "Dosyanın şeması beklenen sentetik veri şemasıyla uyumsuz."
                )

    def __iter__(self) -> Iterator[TensorBatch]:
        """Worker'a ait veriyi okuyup seçilen bölümü döndür."""
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        worker_count = worker.num_workers if worker is not None else 1

        with pq.ParquetFile(self.parquet_path) as parquet_file:
            row_groups = list(
                range(worker_id, parquet_file.num_row_groups, worker_count)
            )

            if not row_groups:
                return

            for batch in parquet_file.iter_batches(
                batch_size=self.batch_size,
                row_groups=row_groups,
                columns=SYNTHETIC_SCHEMA.names,
                use_threads=False,
            ):
                # Veriyi filtrelemeden önce doğrula. Böylece hatalı
                # kayıtlar bölüm seçimi nedeniyle sessizce atlanmaz.
                tensors = self._to_tensors(batch)

                if self.split is None:
                    yield tensors
                    continue

                mask = torch.tensor(
                    [
                        self.splitter.assign(record_id) == self.split
                        for record_id in tensors["record_id"].tolist()
                    ],
                    dtype=torch.bool,
                )

                # Bu ham batch seçilen bölüme ait kayıt içermeyebilir.
                if not mask.any().item():
                    continue

                yield TensorBatch(
                    record_id=tensors["record_id"][mask],
                    numerical=tensors["numerical"][mask],
                    categorical=tensors["categorical"][mask],
                    target=tensors["target"][mask],
                )

    @staticmethod
    def _to_tensors(batch: pa.RecordBatch) -> TensorBatch:
        """Okunan parçayı doğrula ve PyTorch tensörlerine dönüştür."""
        for column in batch.columns:
            if column.null_count:
                raise ValueError("Veri parçasında eksik değer bulundu.")

        arrays = {
            name: batch.column(index).to_numpy(zero_copy_only=False)
            for index, name in enumerate(batch.schema.names)
        }

        if (arrays["record_id"] < 0).any():
            raise ValueError("record_id değerleri negatif olamaz.")

        numerical = np.column_stack(
            [arrays["feature_1"], arrays["feature_2"]]
        ).astype(np.float32, copy=False)

        if not np.isfinite(numerical).all():
            raise ValueError("Sayısal özelliklerde NaN veya sonsuz değer var.")

        categories = arrays["category_id"]
        targets = arrays["target"]

        if not np.isin(categories, [0, 1, 2, 3]).all():
            raise ValueError("category_id değerleri 0–3 arasında olmalıdır.")

        if not np.isin(targets, [0, 1]).all():
            raise ValueError("target değerleri 0 veya 1 olmalıdır.")

        return {
            "record_id": torch.from_numpy(
                arrays["record_id"].astype(np.int64, copy=True)
            ),
            "numerical": torch.from_numpy(numerical),
            "categorical": torch.from_numpy(
                categories.astype(np.int64, copy=True).reshape(-1, 1)
            ),
            "target": torch.from_numpy(
                targets.astype(np.float32, copy=True)
            ),
        }