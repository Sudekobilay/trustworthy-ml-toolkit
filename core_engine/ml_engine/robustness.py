"""Deterministic robustness experiments for tabular binary classifiers.

Three perturbation families are applied to the RAW (unstandardized) numeric
features; categorical features are never perturbed:

* ``gaussian_noise``: x + N(0, (scale * train_std)^2) per cell.
* ``missingness``: each numeric cell is dropped with probability ``rate`` and
  imputed with the TRAINING mean of its feature (mean imputation; the model
  cannot take NaN, so this mirrors the simplest production fallback).
* ``covariate_shift``: one feature (or all features, ``"*"``) is shifted by
  ``k * train_std``.

Each experiment reports its metrics and the delta to the clean metrics
(perturbed - clean). Randomness comes from ``numpy.random.default_rng`` seeded
with ``(seed, experiment index)``, so results are reproducible and independent
of experiment order.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from core_engine.ml_engine.calibration import (
    brier_score,
    expected_calibration_error,
)
from core_engine.ml_engine.ranking_metrics import average_precision, roc_auc

PredictProba = Callable[[NDArray[np.float64], NDArray[np.int64]], NDArray]

NOISE_SCALES = (0.1, 0.5, 1.0)
MISSING_RATES = (0.1, 0.3, 0.5)
SHIFT_KS = (-1.0, 0.5, 1.0, 2.0)
METRICS = ("accuracy", "roc_auc", "pr_auc", "brier", "ece")


def binary_metrics(
    probabilities: NDArray, targets: NDArray
) -> dict[str, float | None]:
    probs = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(targets, dtype=np.int64)
    both = 0 < labels.sum() < labels.size
    return {
        "accuracy": float(((probs >= 0.5).astype(np.int64) == labels).mean()),
        "roc_auc": roc_auc(probs.tolist(), labels.tolist()) if both else None,
        "pr_auc": average_precision(probs.tolist(), labels.tolist()) if both else None,
        "brier": brier_score(probs, labels),
        "ece": expected_calibration_error(probs, labels),
    }


def _deltas(
    metrics: dict[str, float | None], clean: dict[str, float | None]
) -> dict[str, float | None]:
    return {
        name: None
        if metrics[name] is None or clean[name] is None
        else float(metrics[name]) - float(clean[name])  # type: ignore[arg-type]
        for name in METRICS
    }


def run_robustness(
    predict_proba: PredictProba,
    numerical: NDArray,
    categorical: NDArray,
    targets: NDArray,
    train_mean: NDArray,
    train_std: NDArray,
    feature_names: Sequence[str] | None = None,
    seed: int = 0,
    noise_scales: Sequence[float] = NOISE_SCALES,
    missing_rates: Sequence[float] = MISSING_RATES,
    shift_ks: Sequence[float] = SHIFT_KS,
) -> dict[str, object]:
    """Run all experiments; ``predict_proba(raw_numerical, categorical)``."""
    x = np.asarray(numerical, dtype=np.float64)
    cats = np.asarray(categorical, dtype=np.int64)
    y = np.asarray(targets, dtype=np.int64).reshape(-1)
    mean = np.asarray(train_mean, dtype=np.float64).reshape(-1)
    std = np.asarray(train_std, dtype=np.float64).reshape(-1)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError("numerical must be a non-empty (n, d) array.")
    if cats.ndim != 2 or cats.shape[0] != x.shape[0] or y.shape != (x.shape[0],):
        raise ValueError("categorical/targets must match numerical rows.")
    if mean.shape != (x.shape[1],) or std.shape != (x.shape[1],):
        raise ValueError("train_mean/train_std must have one value per feature.")
    if not (np.isfinite(x).all() and np.isfinite(mean).all() and (std >= 0).all()):
        raise ValueError("Inputs must be finite and std non-negative.")
    names = list(feature_names) if feature_names is not None else [
        f"x{i}" for i in range(x.shape[1])
    ]
    if len(names) != x.shape[1]:
        raise ValueError("feature_names length must match numerical columns.")

    def evaluate(values: NDArray[np.float64]) -> dict[str, float | None]:
        probs = np.asarray(predict_proba(values, cats), dtype=np.float64).reshape(-1)
        if probs.shape != y.shape or not np.isfinite(probs).all():
            raise ValueError("predict_proba must return (n,) finite values.")
        return binary_metrics(probs, y)

    clean = evaluate(x)
    experiments: list[dict[str, object]] = []

    def add(kind: str, params: dict[str, object], values: NDArray) -> None:
        metrics = evaluate(values)
        experiments.append(
            {
                "kind": kind,
                "params": params,
                "metrics": metrics,
                "delta": _deltas(metrics, clean),
            }
        )

    index = 0
    for scale in noise_scales:
        rng = np.random.default_rng([seed, index])
        index += 1
        add("gaussian_noise", {"scale_std": float(scale)},
            x + rng.normal(size=x.shape) * (float(scale) * std))
    for rate in missing_rates:
        if not 0.0 <= rate <= 1.0:
            raise ValueError("missing rate must be in [0, 1].")
        rng = np.random.default_rng([seed, index])
        index += 1
        mask = rng.random(x.shape) < rate
        add("missingness", {"rate": float(rate), "imputation": "train_mean"},
            np.where(mask, mean[None, :], x))
    for k in shift_ks:
        for column, name in [(None, "*"), *enumerate(names)]:
            shifted = x.copy()
            if column is None:
                shifted += float(k) * std[None, :]
            else:
                shifted[:, column] += float(k) * std[column]
            add("covariate_shift", {"feature": name, "k_std": float(k)}, shifted)

    return {
        "seed": seed,
        "count": int(y.size),
        "feature_names": names,
        "clean": clean,
        "experiments": experiments,
    }


def torch_predictor(model, scaler) -> PredictProba:  # noqa: ANN001
    """Wrap a TabularMLP + fitted StreamingStandardizer as ``PredictProba``."""
    import torch

    def predict(values: NDArray, categories: NDArray) -> NDArray:
        scaled = torch.from_numpy(scaler.transform(np.asarray(values)))
        cats = torch.from_numpy(np.asarray(categories, dtype=np.int64))
        with torch.inference_mode():
            return torch.sigmoid(model(scaled, cats)).numpy().astype(np.float64)

    return predict
