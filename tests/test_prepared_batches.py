"""Ortak prepared_batches yardımcısının testleri."""

import numpy as np
import torch

from core_engine.data_pipeline.dataset import TensorBatch
from core_engine.features.prepared_batches import prepared_batches
from core_engine.features.standardization import StreamingStandardizer


def _batch(numerical: list[list[float]]) -> TensorBatch:
    count = len(numerical)
    return TensorBatch(
        record_id=torch.arange(count),
        numerical=torch.tensor(numerical, dtype=torch.float32),
        categorical=torch.zeros((count, 1), dtype=torch.int64),
        target=torch.ones(count),
    )


def test_only_numerical_features_are_transformed() -> None:
    train = np.array([[0.0, 10.0], [2.0, 30.0]])
    scaler = StreamingStandardizer().fit([train])
    batch = _batch([[1.0, 20.0], [3.0, 40.0]])

    (result,) = list(prepared_batches([batch], scaler))

    expected = scaler.transform(batch["numerical"].numpy())
    np.testing.assert_allclose(result["numerical"].numpy(), expected)
    assert torch.equal(result["record_id"], batch["record_id"])
    assert torch.equal(result["categorical"], batch["categorical"])
    assert torch.equal(result["target"], batch["target"])


def test_scaler_statistics_are_not_updated() -> None:
    """Validation verisi ölçekleyicinin öğrendiği değerleri değiştirmemeli."""
    scaler = StreamingStandardizer().fit([np.array([[0.0], [2.0]])])
    before = scaler.transform(np.array([[1.0]]))

    list(prepared_batches([_batch([[100.0], [200.0]])], scaler))

    np.testing.assert_array_equal(scaler.transform(np.array([[1.0]])), before)


def test_examples_use_the_shared_helper() -> None:
    """Örnek betikler kendi kopyalarını değil ortak fonksiyonu kullanmalı."""
    from examples import (
        compare_baseline,
        compare_logistic,
        train_tabular,
        verify_saved_model,
    )

    for module in (compare_baseline, compare_logistic, train_tabular, verify_saved_model):
        assert module.prepared_batches is prepared_batches
