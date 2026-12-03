"""Compare OOD scoring methods with synthetic out-of-distribution samples.

Methods (higher score = more out-of-distribution):

* ``mahalanobis_raw``: the existing served method, :class:`MahalanobisDetector`
  fitted on raw (unstandardized) training features.
* ``mahalanobis_standardized``: same detector on standardized features.
* ``knn_standardized``: distance to the k-th nearest training neighbour
  (``sklearn.neighbors.NearestNeighbors``) on standardized features.

Synthetic OOD sets are generated from the in-distribution test features with
``numpy.random.default_rng([seed, index])`` so results are reproducible:
a mean shift of ``k * train_std`` and additive Gaussian noise of
``scale * train_std``. AUROC separates test (label 0) from OOD (label 1).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray
from sklearn.neighbors import NearestNeighbors

from core_engine.ml_engine.ranking_metrics import roc_auc
from core_engine.security.ood import MahalanobisDetector

SHIFT_KS = (1.0, 3.0)
NOISE_SCALES = (1.0, 3.0)
METHODS = ("mahalanobis_raw", "mahalanobis_standardized", "knn_standardized")


class KNNDistanceDetector:
    """Distance to the k-th nearest training sample (Euclidean)."""

    def __init__(self, k: int = 5, max_reference: int | None = 20_000, seed: int = 0):
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive int.")
        self.k = k
        self.max_reference = max_reference
        self.seed = seed
        self._nn: NearestNeighbors | None = None

    def fit(self, values: NDArray) -> KNNDistanceDetector:
        array = MahalanobisDetector._validate(values)
        if self.max_reference is not None and array.shape[0] > self.max_reference:
            rng = np.random.default_rng(self.seed)
            index = np.sort(rng.choice(array.shape[0], self.max_reference, False))
            array = array[index]
        if array.shape[0] < self.k:
            raise ValueError("Need at least k reference samples.")
        self._nn = NearestNeighbors(n_neighbors=self.k).fit(array)
        return self

    def score_samples(self, values: NDArray) -> NDArray[np.float64]:
        if self._nn is None:
            raise RuntimeError("Call fit first.")
        distances, _ = self._nn.kneighbors(MahalanobisDetector._validate(values))
        return distances[:, -1].astype(np.float64)


def _standardizer(
    mean: NDArray, std: NDArray
) -> Callable[[NDArray[np.float64]], NDArray[np.float64]]:
    mu = np.asarray(mean, dtype=np.float64).reshape(-1)
    sigma = np.asarray(std, dtype=np.float64).reshape(-1)
    safe = np.where(sigma > 0, sigma, 1.0)
    return lambda x: (np.asarray(x, dtype=np.float64) - mu) / safe


def synthetic_ood_sets(
    test: NDArray,
    train_std: NDArray,
    seed: int = 0,
    shift_ks: Sequence[float] = SHIFT_KS,
    noise_scales: Sequence[float] = NOISE_SCALES,
) -> list[tuple[str, dict[str, float], NDArray[np.float64]]]:
    x = MahalanobisDetector._validate(test)
    std = np.asarray(train_std, dtype=np.float64).reshape(-1)
    sets: list[tuple[str, dict[str, float], NDArray[np.float64]]] = []
    index = 0
    for k in shift_ks:
        rng = np.random.default_rng([seed, index])
        index += 1
        # Random sign per feature so the shift is not always "up".
        signs = rng.choice([-1.0, 1.0], size=x.shape[1])
        sets.append(("shift", {"k_std": float(k)}, x + float(k) * std * signs))
    for scale in noise_scales:
        rng = np.random.default_rng([seed, index])
        index += 1
        sets.append(
            (
                "noise",
                {"scale_std": float(scale)},
                x + rng.normal(size=x.shape) * float(scale) * std,
            )
        )
    return sets


def _auroc(in_scores: NDArray, out_scores: NDArray) -> float:
    scores = np.concatenate([in_scores, out_scores])
    # roc_auc expects [0, 1]; AUROC only depends on order, so map each score
    # to its (tie-preserving) dense rank scaled into [0, 1].
    _, ranks = np.unique(scores, return_inverse=True)
    scores = ranks / max(int(ranks.max()), 1)
    labels = [0] * len(in_scores) + [1] * len(out_scores)
    return float(roc_auc(scores.tolist(), labels))


def compare_ood_methods(
    train: NDArray,
    test: NDArray,
    train_mean: NDArray,
    train_std: NDArray,
    seed: int = 0,
    k: int = 5,
    shift_ks: Sequence[float] = SHIFT_KS,
    noise_scales: Sequence[float] = NOISE_SCALES,
) -> dict[str, object]:
    """Fit on raw training features, score test vs synthetic OOD sets."""
    train_x = MahalanobisDetector._validate(train)
    test_x = MahalanobisDetector._validate(test)
    if train_x.shape[1] != test_x.shape[1]:
        raise ValueError("train and test must have the same features.")
    scale = _standardizer(train_mean, train_std)

    raw = MahalanobisDetector().fit([train_x])
    standardized = MahalanobisDetector().fit([scale(train_x)])
    knn = KNNDistanceDetector(k=k, seed=seed).fit(scale(train_x))
    scorers: dict[str, Callable[[NDArray[np.float64]], NDArray[np.float64]]] = {
        "mahalanobis_raw": raw.score_samples,
        "mahalanobis_standardized": lambda x: standardized.score_samples(scale(x)),
        "knn_standardized": lambda x: knn.score_samples(scale(x)),
    }
    in_scores = {name: fn(test_x) for name, fn in scorers.items()}

    experiments: list[dict[str, object]] = []
    for kind, params, values in synthetic_ood_sets(
        test_x, train_std, seed, shift_ks, noise_scales
    ):
        experiments.append(
            {
                "kind": kind,
                "params": params,
                "auroc": {
                    name: _auroc(in_scores[name], fn(values))
                    for name, fn in scorers.items()
                },
            }
        )
    mean_auroc = {
        name: float(np.mean([e["auroc"][name] for e in experiments]))  # type: ignore[index]
        for name in METHODS
    }
    return {
        "seed": seed,
        "k": k,
        "train_count": int(train_x.shape[0]),
        "test_count": int(test_x.shape[0]),
        "methods": list(METHODS),
        "experiments": experiments,
        "mean_auroc": mean_auroc,
    }
