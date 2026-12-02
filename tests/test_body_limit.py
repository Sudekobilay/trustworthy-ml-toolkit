"""Buyuk istek govdeleri okunmadan reddedilmeli."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fastapi_boilerplate.app.main import create_app
from tests.artifact_helpers import write_manifest


def test_large_body_is_rejected(
    saved_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(saved_run)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    with TestClient(create_app()) as client:
        response = client.post(
            "/predict",
            content=b"x" * 1_000_001,
            headers={"content-type": "application/json"},
        )
    assert response.status_code == 413


def test_small_request_is_not_affected(
    saved_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(saved_run)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    with TestClient(create_app()) as client:
        assert client.get("/health/live").status_code == 200