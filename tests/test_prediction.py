"""Kaydedilmiş modelle tahmin üreten TabularPredictor testleri."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.prediction import TabularPredictor
from tests.artifact_helpers import (
    write_manifest,
)


def test_predictor_matches_manual_preprocessing(saved_run: Path) -> None:
    """Birleşik tahmin, elle yapılan aynı akışla eşleşmeli."""
    write_manifest(saved_run)

    predictor = TabularPredictor(saved_run)
    artifacts = load_verified_artifacts(saved_run)

    numerical = np.array([[2.0, 3.0], [4.0, 5.0]], dtype=np.float32)
    categorical = np.array([[0], [3]], dtype=np.int64)

    actual = predictor.predict_proba(
        numerical,
        categorical,
        feature_names=["feature_1", "feature_2"],
    )

    with torch.inference_mode():
        expected = torch.sigmoid(
            artifacts.model(
                torch.from_numpy(artifacts.scaler.transform(numerical)),
                torch.from_numpy(categorical),
            )
        ).numpy()

    np.testing.assert_array_equal(actual, expected)
    assert actual.shape == (2,)
    assert ((actual >= 0) & (actual <= 1)).all()


def test_predictor_rejects_wrong_feature_order(saved_run: Path) -> None:
    write_manifest(saved_run)
    predictor = TabularPredictor(saved_run)

    with pytest.raises(ValueError, match="sırası"):
        predictor.predict_proba(
            np.array([[1.0, 2.0]]),
            np.array([[0]], dtype=np.int64),
            feature_names=["feature_2", "feature_1"],
        )


def test_predictor_does_not_truncate_float_categories(saved_run: Path) -> None:
    """1.9 gibi bir kategori sessizce 1'e dönüştürülmemeli."""
    write_manifest(saved_run)
    predictor = TabularPredictor(saved_run)

    with pytest.raises(TypeError, match="tam sayı"):
        predictor.predict_proba(
            np.array([[1.0, 2.0]]),
            np.array([[1.9]]),
            feature_names=["feature_1", "feature_2"],
        )
