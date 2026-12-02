"""Modele bagli kalibrasyon paketi ve API entegrasyonu testleri."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from core_engine.ml_engine.calibration import TemperatureScaler
from core_engine.ml_engine.calibration_bundle import (
    calibrate_probabilities,
    load_bound_calibration,
)
from core_engine.ml_engine.prediction import TabularPredictor
from core_engine.security.integrity import IntegrityError, build_manifest
from fastapi_boilerplate.app.main import create_app
from tests.artifact_helpers import write_manifest

PAYLOAD = {"records": [{"feature_1": 0.5, "feature_2": -0.5, "category_id": 0}]}
HEADERS = {"X-Predict-Key": "test-only-predict-key"}


def _prepare(saved_run: Path, artifact_id: str | None = None) -> Path:
    write_manifest(saved_run)
    directory = saved_run / "calibration"
    directory.mkdir()
    TemperatureScaler(temperature=2.0, calibration_samples=10).save(
        directory / "calibration.json"
    )
    model_manifest = build_manifest(
        saved_run, ["model_state.pt", "preprocessing.json", "report.json"]
    )
    binding = {
        "format_version": 1,
        "model_binding": {
            "artifact_id": artifact_id or saved_run.name,
            "files": model_manifest["files"],
        },
    }
    (directory / "binding.json").write_text(json.dumps(binding), encoding="utf-8")
    manifest = build_manifest(directory, ["calibration.json", "binding.json"])
    (directory / "integrity_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    return directory


def test_bundle_loads_for_its_model(saved_run: Path) -> None:
    loaded = load_bound_calibration(_prepare(saved_run), saved_run)
    assert loaded.scaler.temperature == pytest.approx(2.0)
    assert len(loaded.bundle_sha256) == 64


def test_bundle_for_other_model_is_rejected(saved_run: Path) -> None:
    directory = _prepare(saved_run, artifact_id="other_run")
    with pytest.raises(IntegrityError):
        load_bound_calibration(directory, saved_run)


def test_changed_bundle_file_is_rejected(saved_run: Path) -> None:
    directory = _prepare(saved_run)
    with (directory / "calibration.json").open("ab") as handle:
        handle.write(b"\n")
    with pytest.raises(IntegrityError):
        load_bound_calibration(directory, saved_run)


def test_calibration_keeps_decisions_and_softens() -> None:
    scaler = TemperatureScaler(temperature=2.0, calibration_samples=10)
    raw = np.array([0.1, 0.4, 0.6, 0.9])
    calibrated = calibrate_probabilities(scaler, raw)
    np.testing.assert_array_equal(raw >= 0.5, calibrated >= 0.5)
    assert np.all(np.abs(calibrated - 0.5) < np.abs(raw - 0.5))


def test_api_without_calibration_is_unchanged(
    saved_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(saved_run)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    with TestClient(create_app()) as client:
        body = client.post("/predict", headers=HEADERS, json=PAYLOAD).json()
        info = client.get("/model/info").json()
    assert body["calibrated"] is False
    assert info["calibrated"] is False


def test_api_applies_calibration(
    saved_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _prepare(saved_run)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    monkeypatch.setenv("ML_CALIBRATION_DIR", str(directory))
    raw = TabularPredictor(saved_run).predict_proba(
        np.array([[0.5, -0.5]]), np.array([[0]]), feature_names=["feature_1", "feature_2"]
    )
    expected = calibrate_probabilities(
        TemperatureScaler(temperature=2.0, calibration_samples=10), raw
    )
    with TestClient(create_app()) as client:
        body = client.post("/predict", headers=HEADERS, json=PAYLOAD).json()
        info = client.get("/model/info").json()
    assert body["calibrated"] is True
    assert info["calibrated"] is True
    np.testing.assert_allclose(body["probabilities"], expected, atol=1e-7)


def test_api_refuses_calibration_of_other_model(
    saved_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _prepare(saved_run, artifact_id="other_run")
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    monkeypatch.setenv("ML_CALIBRATION_DIR", str(directory))
    with pytest.raises(IntegrityError):
        with TestClient(create_app()):
            pass
