"""Lojistik regresyonun kategori kodlaması ve öğrenme testleri."""

import pytest
import torch

from core_engine.ml_engine.baselines import TabularLogisticRegression


def test_known_weights_produce_expected_logits() -> None:
    """One-hot kategoriler doğru ağırlığı seçmeli."""
    model = TabularLogisticRegression()

    with torch.no_grad():
        model.linear.weight.copy_(
            torch.tensor([[2.0, -1.0, 0.1, 0.2, 0.3, 0.4]])
        )
        model.linear.bias.fill_(0.5)

    numerical = torch.tensor([[1.0, 2.0], [1.0, 2.0]])
    categorical = torch.tensor([[0], [3]])

    logits = model(numerical, categorical)

    torch.testing.assert_close(logits, torch.tensor([0.6, 0.9]))
    assert sum(p.numel() for p in model.parameters()) == 7


def test_loss_reaches_linear_weights() -> None:
    torch.manual_seed(42)
    model = TabularLogisticRegression()

    logits = model(
        torch.tensor([[1.0, -1.0], [-1.0, 1.0]]),
        torch.tensor([[0], [1]]),
    )
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        torch.tensor([1.0, 0.0]),
    )
    loss.backward()

    gradient = model.linear.weight.grad
    assert gradient is not None
    assert torch.isfinite(gradient).all().item()
    assert gradient.abs().sum().item() > 0


def test_invalid_category_is_rejected() -> None:
    with pytest.raises(ValueError, match="kategori"):
        TabularLogisticRegression()(
            torch.zeros(1, 2),
            torch.tensor([[4]]),
        )