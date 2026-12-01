"""Tahmin kaydında model manifest SHA-256 kimliği testleri."""

import sqlite3
from pathlib import Path
from uuid import uuid4

import pytest

from core_engine.tracing.store import PredictionTraceStore


def _read_sha(path: Path, request_id: str) -> object:
    with sqlite3.connect(path) as connection:
        row = connection.execute(
            "SELECT model_sha256 FROM prediction_traces WHERE request_id = ?",
            (request_id,),
        ).fetchone()
    return row[0]


def test_model_sha_is_saved(tmp_path: Path) -> None:
    path = tmp_path / "traces.db"
    request_id = str(uuid4())
    store = PredictionTraceStore(path)
    try:
        store.save(request_id, "model-v1", [0.3], model_sha256="b" * 64)
    finally:
        store.close()
    assert _read_sha(path, request_id) == "b" * 64


def test_model_sha_defaults_to_null(tmp_path: Path) -> None:
    path = tmp_path / "traces.db"
    request_id = str(uuid4())
    store = PredictionTraceStore(path)
    try:
        store.save(request_id, "model-v1", [0.3])
    finally:
        store.close()
    assert _read_sha(path, request_id) is None


@pytest.mark.parametrize("bad", ["B" * 64, "b" * 63, "z" * 64, 123])
def test_invalid_model_sha_is_rejected_and_nothing_saved(
    tmp_path: Path, bad: object
) -> None:
    path = tmp_path / "traces.db"
    request_id = str(uuid4())
    store = PredictionTraceStore(path)
    try:
        with pytest.raises(ValueError):
            store.save(request_id, "model-v1", [0.3], model_sha256=bad)
        assert store.get(request_id) is None
    finally:
        store.close()


def test_old_trace_table_gets_model_sha_column_without_losing_rows(
    tmp_path: Path,
) -> None:
    path = tmp_path / "legacy.db"
    old_id = str(uuid4())
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE prediction_traces ("
            "request_id VARCHAR(36) PRIMARY KEY, "
            "artifact_id VARCHAR(128) NOT NULL, "
            "created_at_utc VARCHAR(40) NOT NULL, "
            "probabilities JSON NOT NULL, "
            "calibrated BOOLEAN NOT NULL)"
        )
        connection.execute(
            "INSERT INTO prediction_traces VALUES (?, ?, ?, ?, ?)",
            (old_id, "old-model", "2026-01-01T00:00:00+00:00", "[0.4]", 0),
        )

    store = PredictionTraceStore(path)
    try:
        old = store.get(old_id)
        assert old is not None
        assert old["artifact_id"] == "old-model"
        new_id = str(uuid4())
        store.save(new_id, "model-v2", [0.6], model_sha256="c" * 64)
    finally:
        store.close()

    assert _read_sha(path, old_id) is None
    assert _read_sha(path, new_id) == "c" * 64