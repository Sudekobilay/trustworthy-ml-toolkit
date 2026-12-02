"""Guven esikleri ayarlardan okunmali ve dogrulanmali."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fastapi_boilerplate.app.main import create_app
from tests.artifact_helpers import write_manifest


def _start(saved_run: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_manifest(saved_run)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))


def test_default_margins(saved_run: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _start(saved_run, monkeypatch)
    app = create_app()
    with TestClient(app):
        assert app.state.trust_policy.abstain_margin == pytest.approx(0.10)
        assert app.state.trust_policy.reliable_margin == pytest.approx(0.30)


def test_custom_margins(saved_run: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _start(saved_run, monkeypatch)
    monkeypatch.setenv("ML_ABSTAIN_MARGIN", "0.05")
    monkeypatch.setenv("ML_RELIABLE_MARGIN", "0.20")
    app = create_app()
    with TestClient(app):
        assert app.state.trust_policy.abstain_margin == pytest.approx(0.05)
        assert app.state.trust_policy.reliable_margin == pytest.approx(0.20)


def test_invalid_margins_refuse_startup(
    saved_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _start(saved_run, monkeypatch)
    monkeypatch.setenv("ML_ABSTAIN_MARGIN", "0.40")
    monkeypatch.setenv("ML_RELIABLE_MARGIN", "0.30")
    with pytest.raises(ValueError, match="esikleri"):
        with TestClient(create_app()):
            pass