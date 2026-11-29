"""Tablolu MLP modelinin giriş, çıktı ve öğrenme yolu testleri."""

import pytest
import torch
from torch import nn

from core_engine.ml_engine.models import TabularMLP


def make_model() -> TabularMLP:
    return TabularMLP(
        numerical_features=2,
        categorical_cardinalities=[4],
        embedding_dims=[3],
    )


@pytest.mark.parametrize("batch_size", [1, 8])
def test_output_shape_and_finiteness(batch_size: int) -> None:
    model = make_model()

    logits = model(
        torch.zeros(batch_size, 2),
        torch.zeros(batch_size, 1, dtype=torch.int64),
    )

    assert logits.shape == (batch_size,)
    assert torch.isfinite(logits).all().item()


def test_gradients_reach_network_and_embeddings() -> None:
    """Kayıp hem ağ katmanlarına hem embedding'e ulaşmalı."""
    torch.manual_seed(42)
    model = make_model()

    numerical = torch.tensor(
        [[0.2, -0.3], [1.0, 0.5], [-0.7, 0.1], [0.4, 0.8]]
    )
    categorical = torch.tensor([[0], [1], [2], [3]])
    targets = torch.tensor([0.0, 1.0, 0.0, 1.0])

    logits = model(numerical, categorical)
    loss = nn.BCEWithLogitsLoss()(logits, targets)
    loss.backward()

    embedding_gradient = model.embeddings[0].weight.grad
    output_gradient = model.network[-1].weight.grad

    assert embedding_gradient is not None
    assert torch.isfinite(embedding_gradient).all().item()
    assert embedding_gradient.abs().sum().item() > 0

    assert output_gradient is not None
    assert torch.isfinite(output_gradient).all().item()
    assert output_gradient.abs().sum().item() > 0


@pytest.mark.parametrize("category", [-1, 4])
def test_out_of_range_category_is_rejected(category: int) -> None:
    with pytest.raises(ValueError, match="kategori kimliği"):
        make_model()(
            torch.zeros(1, 2),
            torch.tensor([[category]]),
        )


def test_wrong_numerical_shape_is_rejected() -> None:
    with pytest.raises(ValueError, match="Sayısal özellik"):
        make_model()(
            torch.zeros(2, 3),
            torch.zeros(2, 1, dtype=torch.int64),
        )


def test_float_categories_are_rejected() -> None:
    with pytest.raises(TypeError, match="int64"):
        make_model()(torch.zeros(2, 2), torch.zeros(2, 1))


def test_nonfinite_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="NaN"):
        make_model()(
            torch.tensor([[float("nan"), 0.0]]),
            torch.tensor([[0]]),
        )