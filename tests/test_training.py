"""Eğitimde güncelleme ve değerlendirmede ağırlıkların korunması."""

import pytest
import torch

from core_engine.data_pipeline.dataset import TensorBatch
from core_engine.ml_engine.models import TabularMLP
from core_engine.ml_engine.training import run_epoch


def make_model() -> TabularMLP:
    torch.manual_seed(42)
    return TabularMLP(
        numerical_features=2,
        categorical_cardinalities=[4],
        embedding_dims=[3],
    )


def make_batch() -> TensorBatch:
    return {
        "record_id": torch.arange(4),
        "numerical": torch.tensor(
            [[0.2, -0.3], [1.0, 0.5], [-0.7, 0.1], [0.4, 0.8]]
        ),
        "categorical": torch.tensor([[0], [1], [2], [3]]),
        "target": torch.tensor([0.0, 1.0, 0.0, 1.0]),
    }


def test_training_updates_parameters() -> None:
    model = make_model()
    before = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    metrics = run_epoch(model, [make_batch()], optimizer)

    assert metrics.samples == 4
    assert metrics.loss > 0
    assert 0 <= metrics.accuracy <= 1
    assert any(
        not torch.equal(old, current)
        for old, current in zip(before, model.parameters(), strict=True)
    )


def test_evaluation_preserves_parameters_and_has_no_gradients() -> None:
    model = make_model()
    before = [parameter.detach().clone() for parameter in model.parameters()]

    metrics = run_epoch(model, [make_batch()])

    assert metrics.samples == 4
    assert not model.training

    for old, current in zip(before, model.parameters(), strict=True):
        assert torch.equal(old, current)
        assert current.grad is None


def test_metrics_do_not_depend_on_batch_boundaries() -> None:
    """Değerlendirme metrikleri parçaların büyüklüğünden etkilenmemeli."""
    model = make_model()
    batch = make_batch()

    parts = [
        TensorBatch(
            record_id=batch["record_id"][:1],
            numerical=batch["numerical"][:1],
            categorical=batch["categorical"][:1],
            target=batch["target"][:1],
        ),
        TensorBatch(
            record_id=batch["record_id"][1:],
            numerical=batch["numerical"][1:],
            categorical=batch["categorical"][1:],
            target=batch["target"][1:],
        ),
    ]

    whole = run_epoch(model, [batch])
    divided = run_epoch(model, parts)

    assert divided.samples == whole.samples
    assert divided.loss == pytest.approx(whole.loss, abs=1e-6)
    assert divided.accuracy == whole.accuracy


def test_empty_data_is_rejected() -> None:
    with pytest.raises(ValueError, match="kayıt"):
        run_epoch(make_model(), [])