"""Tahmin kayıtlarının kalıcılık ve doğrulama testleri."""

from datetime import datetime
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy.exc import IntegrityError

from core_engine.tracing.store import PredictionTraceStore


def test_trace_survives_store_reopening(tmp_path: Path) -> None:
    """Depo kapatılıp açıldığında sonuç korunmalı."""
    path = tmp_path / "traces.db"
    request_id = str(uuid4())

    store = PredictionTraceStore(path)
    try:
        store.save(request_id, "model-v1", [0.2, 0.8])
    finally:
        store.close()

    reopened = PredictionTraceStore(path)
    try:
        trace = reopened.get(request_id)
        assert trace is not None
        assert trace["artifact_id"] == "model-v1"
        assert trace["probabilities"] == [0.2, 0.8]
        assert trace["calibrated"] is False

        timestamp = datetime.fromisoformat(trace["created_at_utc"])
        assert timestamp.utcoffset().total_seconds() == 0

        assert set(trace) == {
            "request_id",
            "artifact_id",
            "created_at_utc",
            "probabilities",
            "calibrated",
            "ood",
            "model_sha256",
            "trust",
        }
        assert trace["model_sha256"] is None
        assert trace["trust"] is None
        # OOD verilmeden kaydedilen tahminde ood alanı None olmalı.
        assert trace["ood"] is None
    finally:
        reopened.close()


def test_duplicate_id_does_not_replace_existing_trace(tmp_path: Path) -> None:
    store = PredictionTraceStore(tmp_path / "traces.db")
    request_id = str(uuid4())

    try:
        store.save(request_id, "original", [0.2])

        with pytest.raises(IntegrityError):
            store.save(request_id, "replacement", [0.9])

        trace = store.get(request_id)
        assert trace is not None
        assert trace["artifact_id"] == "original"
        assert trace["probabilities"] == [0.2]
    finally:
        store.close()


def test_missing_trace_returns_none(tmp_path: Path) -> None:
    store = PredictionTraceStore(tmp_path / "traces.db")
    try:
        assert store.get(str(uuid4())) is None
    finally:
        store.close()


@pytest.mark.parametrize("values", [[], [float("nan")], [1.1]])
def test_invalid_probabilities_are_rejected(
    tmp_path: Path,
    values: list[float],
) -> None:
    store = PredictionTraceStore(tmp_path / "traces.db")
    request_id = str(uuid4())

    try:
        with pytest.raises(ValueError):
            store.save(request_id, "model-v1", values)

        assert store.get(request_id) is None
    finally:
        store.close()