"""Standartlaştırma istatistiklerini kaydetme ve yükleme testleri."""

import json
from pathlib import Path

import numpy as np
import pytest

from core_engine.features.standardization import StreamingStandardizer


def test_saved_scaler_reproduces_transformation(tmp_path: Path) -> None:
    """Yeniden yükleme, aynı girdide aynı sonucu üretmeli."""
    training = np.array([[1.0, 10.0], [3.0, 20.0], [5.0, 30.0]])
    evaluation = np.array([[7.0, 40.0]])

    original = StreamingStandardizer().fit([training])
    path = original.save(
        tmp_path / "preprocessing.json",
        ["feature_1", "feature_2"],
    )

    restored = StreamingStandardizer.load(
        path,
        expected_feature_names=["feature_1", "feature_2"],
    )

    np.testing.assert_array_equal(
        original.transform(evaluation),
        restored.transform(evaluation),
    )
    assert restored.n_samples_seen_ == 3


def test_reversed_feature_order_is_rejected(tmp_path: Path) -> None:
    scaler = StreamingStandardizer().fit([np.array([[1.0, 2.0]])])
    path = scaler.save(tmp_path / "scaler.json", ["first", "second"])

    with pytest.raises(ValueError, match="sütun sırası"):
        StreamingStandardizer.load(path, ["second", "first"])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("format_version", 99),
        ("n_samples_seen", 0),
        ("scale", [0.0, 1.0]),
        ("scale", [-1.0, 1.0]),
        ("mean", [1.0]),
        ("mean", ["invalid", 1.0]),
    ],
)
def test_invalid_artifact_is_rejected(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    scaler = StreamingStandardizer().fit([np.array([[1.0, 2.0]])])
    path = scaler.save(tmp_path / "scaler.json", ["first", "second"])

    payload = json.loads(path.read_text(encoding="utf-8"))
    payload[field] = value
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError):
        StreamingStandardizer.load(path, ["first", "second"])


def test_unfitted_scaler_cannot_be_saved(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        StreamingStandardizer().save(tmp_path / "scaler.json", ["first"])