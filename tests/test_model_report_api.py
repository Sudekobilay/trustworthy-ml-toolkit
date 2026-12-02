"""GET /model/report testleri."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core_engine.ml_engine.evaluation_report import write_report
from core_engine.ml_engine.registry import manifest_sha256
from core_engine.security.integrity import IntegrityError
from fastapi_boilerplate.app.main import create_app
from tests.artifact_helpers import write_manifest

READ_KEY = "test-only-trace-read-key"
SPLITS = {"test": {"count": 10, "roc_auc": 0.8}}


def _setup(saved_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
           sha: str | None = None) -> Path:
    write_manifest(saved_run)
    out = tmp_path / "report"
    write_report(out, sha or manifest_sha256(saved_run), SPLITS)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    monkeypatch.setenv("ML_REPORT_DIR", str(out))
    monkeypatch.setenv("ML_TRACE_READ_KEY", READ_KEY)
    return out


def test_report_is_served_with_read_key(
    saved_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(saved_run, tmp_path, monkeypatch)
    with TestClient(create_app()) as client:
        response = client.get("/model/report", headers={"X-Trace-Read-Key": READ_KEY})
    assert response.status_code == 200
    body = response.json()
    assert body["model_sha256"] == manifest_sha256(saved_run)
    assert body["splits"] == SPLITS


def test_report_requires_read_key(
    saved_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(saved_run, tmp_path, monkeypatch)
    with TestClient(create_app()) as client:
        missing = client.get("/model/report")
        wrong = client.get("/model/report", headers={"X-Trace-Read-Key": "yanlis"})
    assert missing.status_code in (401, 403)
    assert wrong.status_code in (401, 403)


def test_report_not_configured_returns_404(
    saved_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(saved_run)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    monkeypatch.setenv("ML_TRACE_READ_KEY", READ_KEY)
    with TestClient(create_app()) as client:
        response = client.get("/model/report", headers={"X-Trace-Read-Key": READ_KEY})
    assert response.status_code == 404


def test_report_of_other_model_blocks_startup(
    saved_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(saved_run, tmp_path, monkeypatch, sha="0" * 64)
    with pytest.raises(IntegrityError):
        with TestClient(create_app()):
            pass
