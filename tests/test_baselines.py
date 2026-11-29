"""Sabit olasılık modelinin testleri."""

import pytest
import torch

from core_engine.ml_engine.baselines import ConstantBinaryModel


def test_probability_is_learned_from_training_labels() -> None:
    model = ConstantBinaryModel.from_targets(
        [
            torch.tensor([1.0, 1.0]),
            torch.tensor([1.0, 0.0]),
        ]
    )

    # Üç pozitif / dört kayıt; smoothing ile (3 + 1) / (4 + 2).
    actual = torch.sigmoid(model.constant_logit).item()
    assert actual == pytest.approx(4 / 6)


def test_prediction_does_not_depend_on_feature_values() -> None:
    model = ConstantBinaryModel(0.7)

    numerical = torch.tensor([[0.0, 0.0], [100.0, -100.0]])
    categorical = torch.tensor([[0], [3]])

    probabilities = torch.sigmoid(model(numerical, categorical))

    torch.testing.assert_close(
        probabilities,
        torch.tensor([0.7, 0.7]),
    )


def test_single_class_training_produces_finite_logit() -> None:
    model = ConstantBinaryModel.from_targets([torch.ones(10)])
    assert torch.isfinite(model.constant_logit).item()


def test_empty_training_is_rejected() -> None:
    with pytest.raises(ValueError):
        ConstantBinaryModel.from_targets([])


def test_invalid_target_is_rejected() -> None:
    with pytest.raises(ValueError):
        ConstantBinaryModel.from_targets([torch.tensor([0.0, 2.0])])