"""GET /registry testleri."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core_engine.ml_engine.registry import ModelRegistry
from fastapi_boilerplate.app.main import create_app
from tests.artifact_helpers import write_manifest

READ_KEY = "test-only-trace-read-key"
HEADERS = {"X-Trace-Read-Key": READ_KEY}


def _setup(
    saved_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[ModelRegistry, str]:
    write_manifest(saved_run)
    registry = ModelRegistry(tmp_path / "registry" / "events.jsonl")
    sha = registry.register(saved_run)
    registry.promote(sha)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    monkeypatch.setenv("ML_REGISTRY_PATH", str(registry.path))
    monkeypatch.setenv("ML_TRACE_READ_KEY", READ_KEY)
    return registry, sha


def test_registry_lists_models_without_local_paths(
    saved_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, sha = _setup(saved_run, tmp_path, monkeypatch)
    with TestClient(create_app()) as client:
        response = client.get("/registry", headers=HEADERS)
    assert response.status_code == 200
    body = response.json()
    assert body["active_model_sha256"] == sha
    assert body["serving_model_sha256"] == sha
    assert body["models"] == [
        {"model_sha256": sha, "run_id": saved_run.name, "status": "active"}
    ]
    assert str(tmp_path) not in response.text


def test_registry_requires_read_key(
    saved_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _setup(saved_run, tmp_path, monkeypatch)
    with TestClient(create_app()) as client:
        missing = client.get("/registry")
        wrong = client.get("/registry", headers={"X-Trace-Read-Key": "yanlis"})
    assert missing.status_code in (401, 403)
    assert wrong.status_code in (401, 403)


def test_registry_not_configured_returns_404(
    saved_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(saved_run)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    monkeypatch.setenv("ML_TRACE_READ_KEY", READ_KEY)
    with TestClient(create_app()) as client:
        response = client.get("/registry", headers=HEADERS)
    assert response.status_code == 404


def test_registry_is_read_fresh_and_never_written(
    saved_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry, sha = _setup(saved_run, tmp_path, monkeypatch)
    with TestClient(create_app()) as client:
        registry.retire(sha, note="test")
        before = registry.path.read_bytes()
        body = client.get("/registry", headers=HEADERS).json()
        assert registry.path.read_bytes() == before
    assert body["active_model_sha256"] is None
    assert body["models"][0]["status"] == "retired"


def test_corrupt_registry_returns_503(
    saved_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry, _ = _setup(saved_run, tmp_path, monkeypatch)
    with TestClient(create_app()) as client:
        with registry.path.open("a", encoding="utf-8") as handle:
            handle.write("bozuk satir\n")
        response = client.get("/registry", headers=HEADERS)
    assert response.status_code == 503
