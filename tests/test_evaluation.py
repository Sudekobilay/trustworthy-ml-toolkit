"""İkili sınıflandırma metriklerinin doğrulanması."""

import pytest
import torch
from torch import nn

from core_engine.data_pipeline.dataset import TensorBatch
from core_engine.ml_engine.evaluation import evaluate_binary


class FixedLogitModel(nn.Module):
    """Testte ilk sayısal sütunu logit olarak kullan."""

    def forward(
        self,
        numerical: torch.Tensor,
        categorical: torch.Tensor,
    ) -> torch.Tensor:
        return numerical[:, 0]


def make_batch(logits: list[float], targets: list[float]) -> TensorBatch:
    return {
        "record_id": torch.arange(len(targets)),
        "numerical": torch.tensor(logits, dtype=torch.float32).reshape(-1, 1),
        "categorical": torch.zeros(len(targets), 1, dtype=torch.int64),
        "target": torch.tensor(targets, dtype=torch.float32),
    }


def test_known_confusion_matrix() -> None:
    model = FixedLogitModel()
    batch = make_batch(
        logits=[2, 1, -1, -2, 3],
        targets=[1, 0, 1, 0, 1],
    )

    result = evaluate_binary(model, [batch])

    assert result.true_positive == 2
    assert result.true_negative == 1
    assert result.false_positive == 1
    assert result.false_negative == 1
    assert result.samples == 5
    assert result.accuracy == pytest.approx(3 / 5)
    assert result.precision == pytest.approx(2 / 3)
    assert result.recall == pytest.approx(2 / 3)
    assert result.f1 == pytest.approx(2 / 3)


def test_no_positive_predictions() -> None:
    result = evaluate_binary(
        FixedLogitModel(),
        [make_batch([-1, -2], [1, 0])],
    )

    assert result.precision == 0.0
    assert result.recall == 0.0
    assert result.f1 == 0.0


def test_batch_boundaries_do_not_change_metrics() -> None:
    model = FixedLogitModel()

    whole = evaluate_binary(
        model,
        [make_batch([2, -1, 3], [1, 1, 0])],
    )
    divided = evaluate_binary(
        model,
        [
            make_batch([2], [1]),
            make_batch([-1, 3], [1, 0]),
        ],
    )

    assert whole.loss == pytest.approx(divided.loss, abs=1e-6)
    assert whole.f1 == divided.f1
    assert whole.samples == divided.samples


def test_previous_model_mode_is_restored() -> None:
    model = FixedLogitModel()
    model.train()

    evaluate_binary(model, [make_batch([1], [1])])

    assert model.training


def test_empty_evaluation_is_rejected() -> None:
    with pytest.raises(ValueError):
        evaluate_binary(FixedLogitModel(), [])