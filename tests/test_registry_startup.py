"""Registry tanimliysa sunucu yalnizca aktif modelle acilmali."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core_engine.ml_engine.registry import ModelRegistry
from fastapi_boilerplate.app.main import create_app
from tests.artifact_helpers import write_manifest


def test_startup_refuses_model_not_active(
    saved_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(saved_run)
    registry_path = tmp_path / "events.jsonl"
    ModelRegistry(registry_path).register(saved_run)

    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    monkeypatch.setenv("ML_REGISTRY_PATH", str(registry_path))

    with pytest.raises(RuntimeError, match="aktif degil"):
        with TestClient(create_app()):
            pass


def test_startup_accepts_active_model(
    saved_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(saved_run)
    registry_path = tmp_path / "events.jsonl"
    registry = ModelRegistry(registry_path)
    registry.promote(registry.register(saved_run))

    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    monkeypatch.setenv("ML_REGISTRY_PATH", str(registry_path))

    with TestClient(create_app()) as client:
        assert client.get("/health/live").status_code == 200