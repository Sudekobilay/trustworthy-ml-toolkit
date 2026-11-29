"""Mahalanobis uzaklığı ve parçalı öğrenme testleri."""

import json
from pathlib import Path

import numpy as np
import pytest

from core_engine.security.ood import MahalanobisDetector


def reference_data() -> np.ndarray:
    return np.array(
        [
            [-1.0, -1.0],
            [-1.0, 1.0],
            [1.0, -1.0],
            [1.0, 1.0],
        ]
    )


def test_known_squared_distances() -> None:
    detector = MahalanobisDetector().fit([reference_data()])

    scores = detector.score_samples(
        np.array([[0.0, 0.0], [1.0, 1.0]])
    )

    np.testing.assert_allclose(
        scores,
        [0.0, 2.0 / (1.0 + 1e-6)],
    )
    assert detector.n_samples_seen_ == 4


def test_chunked_fit_matches_full_fit() -> None:
    values = reference_data()

    whole = MahalanobisDetector().fit([values])
    chunked = MahalanobisDetector().fit([values[:1], values[1:]])

    sample = np.array([[0.5, -0.2], [5.0, 6.0]])

    np.testing.assert_allclose(
        whole.score_samples(sample),
        chunked.score_samples(sample),
        atol=1e-10,
    )


def test_far_sample_has_larger_distance() -> None:
    detector = MahalanobisDetector().fit([reference_data()])

    near, far = detector.score_samples(
        np.array([[0.1, 0.1], [10.0, 10.0]])
    )

    assert far > near


def test_score_before_fit_is_rejected() -> None:
    with pytest.raises(RuntimeError):
        MahalanobisDetector().score_samples(np.array([[1.0, 2.0]]))


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan")])
def test_invalid_regularization_is_rejected(value: float) -> None:
    with pytest.raises(ValueError):
        MahalanobisDetector(regularization=value)

def test_saved_detector_reproduces_scores(tmp_path: Path) -> None:
    original = MahalanobisDetector().fit([reference_data()])
    path = original.save(tmp_path / "detector.json")

    restored = MahalanobisDetector.load(path)
    samples = np.array([[0.1, -0.2], [8.0, 8.0]])

    np.testing.assert_array_equal(
        original.score_samples(samples),
        restored.score_samples(samples),
    )
    assert restored.n_samples_seen_ == original.n_samples_seen_


def test_unfitted_detector_cannot_be_saved(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        MahalanobisDetector().save(tmp_path / "detector.json")


@pytest.mark.parametrize(
    "matrix",
    [
        [[1.0, 0.5], [0.0, 1.0]],
        [[0.0, 0.0], [0.0, 1.0]],
        [[1.0]],
    ],
)
def test_invalid_saved_cholesky_is_rejected(
    tmp_path: Path,
    matrix: list[list[float]],
) -> None:
    detector = MahalanobisDetector().fit([reference_data()])
    path = detector.save(tmp_path / "detector.json")

    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["cholesky"] = matrix
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError):
        MahalanobisDetector.load(path)