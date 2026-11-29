"""Standartlaştırma ve eğitim verisi istatistiklerinin korunması."""

import numpy as np
import pytest

from core_engine.features.standardization import StreamingStandardizer


def test_chunked_fit_matches_numpy() -> None:
    """Parçalı hesap, bütün veri üzerindeki hesapla eşleşmeli."""
    values = np.array(
        [[1, 10], [2, 20], [4, 30], [8, 40], [16, 50]],
        dtype=np.float64,
    )

    scaler = StreamingStandardizer().fit(
        [values[:2], values[2:4], values[4:]]
    )

    np.testing.assert_allclose(scaler.mean_, values.mean(axis=0))
    np.testing.assert_allclose(scaler.scale_, values.std(axis=0))
    assert scaler.n_samples_seen_ == 5

    transformed = scaler.transform(values)
    np.testing.assert_allclose(transformed.mean(axis=0), 0, atol=1e-6)
    np.testing.assert_allclose(transformed.std(axis=0), 1, atol=1e-6)


def test_validation_data_does_not_change_training_statistics() -> None:
    """Değerlendirme verisi öğrenilen istatistikleri değiştirmemeli."""
    training = np.array([[0.0], [2.0]])
    validation = np.array([[100.0]])

    scaler = StreamingStandardizer().fit([training])
    result = scaler.transform(validation)

    np.testing.assert_allclose(result, [[99.0]])
    np.testing.assert_allclose(scaler.mean_, [1.0])
    np.testing.assert_allclose(scaler.scale_, [1.0])
    assert scaler.n_samples_seen_ == 2


def test_constant_feature_and_input_preservation() -> None:
    values = np.array([[5.0, 1.0], [5.0, 3.0]])
    original = values.copy()

    scaler = StreamingStandardizer().fit([values])
    transformed = scaler.transform(values)

    np.testing.assert_array_equal(values, original)
    np.testing.assert_allclose(transformed[:, 0], 0)
    assert transformed.dtype == np.float32


def test_transform_before_fit_is_rejected() -> None:
    with pytest.raises(RuntimeError):
        StreamingStandardizer().transform(np.array([[1.0]]))


def test_empty_fit_is_rejected() -> None:
    with pytest.raises(ValueError):
        StreamingStandardizer().fit([])


def test_nonfinite_values_are_rejected() -> None:
    with pytest.raises(ValueError):
        StreamingStandardizer().fit([np.array([[np.nan]])])


def test_mismatched_features_are_rejected() -> None:
    scaler = StreamingStandardizer().fit([np.array([[1.0, 2.0]])])

    with pytest.raises(ValueError):
        scaler.transform(np.array([[1.0]]))