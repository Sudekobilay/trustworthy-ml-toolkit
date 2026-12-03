"""schema_version tablosu: ek, fail-closed, asla dusurulmez."""

import sqlite3
from pathlib import Path
from uuid import uuid4

import pytest

from core_engine.tracing.store import (
    SCHEMA_VERSION,
    PredictionTraceStore,
    SchemaVersionError,
)


def _version(path: Path) -> list[tuple]:
    with sqlite3.connect(path) as conn:
        return conn.execute("SELECT id, version FROM schema_version").fetchall()


def test_fresh_db_gets_current_version(tmp_path: Path) -> None:
    path = tmp_path / "t.db"
    store = PredictionTraceStore(path)
    try:
        assert store.schema_version == SCHEMA_VERSION == 2
    finally:
        store.close()
    assert _version(path) == [(1, SCHEMA_VERSION)]
    store = PredictionTraceStore(path)  # yeniden acmak tek satiri korur
    store.close()
    assert _version(path) == [(1, SCHEMA_VERSION)]


def test_legacy_db_gets_version_and_rows_untouched(tmp_path: Path) -> None:
    path = tmp_path / "t.db"
    request_id = str(uuid4())
    store = PredictionTraceStore(path)
    store.save(request_id, "model-v1", [0.2, 0.8])
    store.close()
    with sqlite3.connect(path) as conn:
        # Gercek bir Alembic oncesi (v1) veritabani: iki tablo da yok.
        conn.execute("DROP TABLE schema_version")
        conn.execute("DROP TABLE alembic_version")
        before = conn.execute("SELECT * FROM prediction_traces").fetchall()

    store = PredictionTraceStore(path)
    try:
        assert store.schema_version == SCHEMA_VERSION
        assert store.get(request_id)["artifact_id"] == "model-v1"
    finally:
        store.close()
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT * FROM prediction_traces").fetchall() == before
    assert _version(path) == [(1, SCHEMA_VERSION)]


def test_newer_version_refuses_to_open(tmp_path: Path) -> None:
    path = tmp_path / "t.db"
    PredictionTraceStore(path).close()
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE schema_version SET version = 99")
    with pytest.raises(SchemaVersionError, match="99"):
        PredictionTraceStore(path)
    assert _version(path) == [(1, 99)]  # asla dusurulmez


def test_older_version_is_upgraded(tmp_path: Path) -> None:
    path = tmp_path / "t.db"
    PredictionTraceStore(path).close()
    with sqlite3.connect(path) as conn:
        # Alembic oncesi, eski surum damgali veritabani.
        conn.execute("UPDATE schema_version SET version = 1")
        conn.execute("DROP TABLE alembic_version")
    PredictionTraceStore(path).close()
    assert _version(path) == [(1, SCHEMA_VERSION)]
