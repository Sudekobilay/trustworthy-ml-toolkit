"""Öğrenilmiş standartlaştırmayı veri parçalarına uygulayan ortak yardımcı."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import torch

from core_engine.data_pipeline.dataset import TensorBatch
from core_engine.features.standardization import StreamingStandardizer


def prepared_batches(
    batches: Iterable[TensorBatch],
    scaler: StreamingStandardizer,
) -> Iterator[TensorBatch]:
    """Öğrenilmiş dönüşümü uygula; istatistikleri yeniden öğrenme.

    Yalnızca sayısal özellikler dönüştürülür. Kimlik, kategori ve hedef
    alanları olduğu gibi aktarılır. Ölçekleyici yalnızca train verisinden
    öğrenilmiş olmalıdır; bu fonksiyon onu güncellemez.
    """
    for batch in batches:
        yield TensorBatch(
            record_id=batch["record_id"],
            numerical=torch.from_numpy(
                scaler.transform(batch["numerical"].numpy())
            ),
            categorical=batch["categorical"],
            target=batch["target"],
        )
