"""Drift referansi ve GET /monitoring/drift testleri."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from core_engine.ml_engine.drift import psi, psi_from_bins, reference_bins
from core_engine.ml_engine.drift_reference import (
    build_reference,
    load_reference,
    write_reference,
)
from core_engine.ml_engine.registry import manifest_sha256
from core_engine.security.integrity import IntegrityError
from fastapi_boilerplate.app.main import create_app
from tests.artifact_helpers import write_manifest

READ = {"X-Trace-Read-Key": "test-only-trace-read-key"}
PREDICT = {"X-Predict-Key": "test-only-predict-key"}
RECORD = {"feature_1": 0.5, "feature_2": -0.5, "category_id": 0}


def test_saved_bins_give_same_psi_as_raw_data() -> None:
    rng = np.random.default_rng(0)
    reference = rng.normal(size=2000)
    current = rng.normal(0.5, 1.0, size=500)
    edges, shares = reference_bins(reference)
    assert psi_from_bins(edges, shares, current) == pytest.approx(psi(reference, current))


def test_invalid_bins_are_rejected() -> None:
    with pytest.raises(ValueError):
        psi_from_bins([0.0, 1.0], [0.5, 0.5], [0.2])


def test_reference_is_bound_and_not_overwritten(saved_run: Path, tmp_path: Path) -> None:
    write_manifest(saved_run)
    payload = build_reference(manifest_sha256(saved_run), [0.1, 0.5, 0.9] * 10, False)
    out = tmp_path / "drift"
    write_reference(out, payload)
    assert load_reference(out, saved_run)["calibrated"] is False
    with pytest.raises(FileExistsError):
        write_reference(out, payload)
    other = tmp_path / "other"
    write_reference(other, build_reference("0" * 64, [0.1, 0.9], False))
    with pytest.raises(IntegrityError):
        load_reference(other, saved_run)


def _setup(saved_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
           calibrated: bool = False) -> None:
    write_manifest(saved_run)
    rng = np.random.default_rng(1)
    payload = build_reference(
        manifest_sha256(saved_run), rng.uniform(size=1000).tolist(), calibrated
    )
    out = tmp_path / "drift"
    write_reference(out, payload)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    monkeypatch.setenv("ML_DRIFT_REFERENCE_DIR", str(out))
    monkeypatch.setenv("ML_TRACE_READ_KEY", READ["X-Trace-Read-Key"])


def test_drift_endpoint_reports_psi(
    saved_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(saved_run, tmp_path, monkeypatch)
    with TestClient(create_app()) as client:
        empty = client.get("/monitoring/drift", headers=READ).json()
        client.post("/predict", headers=PREDICT, json={"records": [RECORD] * 5})
        body = client.get("/monitoring/drift", headers=READ).json()
    assert empty["records"] == 0 and empty["probability_psi"] is None
    assert body["requests"] == 1 and body["records"] == 5
    assert body["reliable"] is False
    assert body["probability_level"] in {"stable", "warning", "drift"}
    assert body["probability_psi"] >= 0


def test_drift_ignores_records_with_other_calibration_state(
    saved_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(saved_run, tmp_path, monkeypatch, calibrated=True)
    with TestClient(create_app()) as client:
        client.post("/predict", headers=PREDICT, json={"records": [RECORD]})
        body = client.get("/monitoring/drift", headers=READ).json()
    assert body["records"] == 0


def test_drift_requires_read_key_and_config(
    saved_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(saved_run, tmp_path, monkeypatch)
    with TestClient(create_app()) as client:
        assert client.get("/monitoring/drift").status_code in (401, 403)
        assert client.get("/monitoring/drift?last=0", headers=READ).status_code == 422
    monkeypatch.delenv("ML_DRIFT_REFERENCE_DIR")
    with TestClient(create_app()) as client:
        assert client.get("/monitoring/drift", headers=READ).status_code == 404


def test_reference_of_other_model_blocks_startup(
    saved_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(saved_run)
    out = tmp_path / "drift"
    write_reference(out, build_reference("0" * 64, [0.1, 0.9], False))
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    monkeypatch.setenv("ML_DRIFT_REFERENCE_DIR", str(out))
    with pytest.raises(IntegrityError):
        with TestClient(create_app()):
            pass
