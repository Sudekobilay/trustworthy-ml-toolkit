"""Agac modeli yardimcilarinin testleri."""

import numpy as np
import pytest
import torch

pytest.importorskip("sklearn")

from core_engine.ml_engine.tree_baselines import (  # noqa: E402
    batches_to_arrays,
    build_tree_models,
)


def _batch(categories: list[int], seed: int = 0) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    size = len(categories)
    numerical = torch.randn(size, 2, generator=generator)
    target = (numerical[:, 0] > 0).to(torch.float32)
    return {
        "record_id": torch.arange(size),
        "numerical": numerical,
        "categorical": torch.tensor(categories, dtype=torch.long),
        "target": target,
    }


def test_arrays_have_one_hot_categories() -> None:
    features, targets = batches_to_arrays([_batch([0, 1, 2, 3])])
    assert features.shape == (4, 6)
    assert np.array_equal(features[:, 2:], np.eye(4))
    assert targets.shape == (4,)


def test_out_of_range_category_is_rejected() -> None:
    with pytest.raises(ValueError):
        batches_to_arrays([_batch([0, 4])])


def test_empty_batches_are_rejected() -> None:
    with pytest.raises(ValueError):
        batches_to_arrays([])


def test_models_fit_and_are_reproducible() -> None:
    categories = [i % 4 for i in range(400)]
    features, targets = batches_to_arrays([_batch(categories, seed=1)])
    first = build_tree_models(seed=42)
    second = build_tree_models(seed=42)
    for name, model in first.items():
        model.fit(features, targets)
        second[name].fit(features, targets)
        probabilities = model.predict_proba(features)[:, 1]
        assert np.all((probabilities >= 0) & (probabilities <= 1))
        assert np.array_equal(
            probabilities, second[name].predict_proba(features)[:, 1]
        )