"""Alembic migration testleri: bos/v1/v2 -> head, satirlar bayt bayt korunur."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from uuid import uuid4

import pytest

pytest.importorskip("alembic")

from core_engine.tracing import migrate  # noqa: E402
from core_engine.tracing.store import PredictionTraceStore  # noqa: E402

SHA = "b" * 64
HEAD = "0001_baseline"
TABLES = (
    "prediction_traces",
    "prediction_ood_evaluations",
    "prediction_trust_evaluations",
    "prediction_feedback",
    "prediction_inputs",
)

# Alembic ve schema_version oncesi (v1) sema: sonradan eklenen sutunlar,
# feedback/inputs tablolari ve indeks yok.
V1_SCHEMA = """
CREATE TABLE prediction_traces (
    request_id VARCHAR(36) NOT NULL PRIMARY KEY,
    artifact_id VARCHAR(128) NOT NULL,
    created_at_utc VARCHAR(40) NOT NULL,
    probabilities JSON NOT NULL,
    calibrated BOOLEAN NOT NULL
);
CREATE TABLE prediction_ood_evaluations (
    request_id VARCHAR(36) NOT NULL PRIMARY KEY
        REFERENCES prediction_traces (request_id),
    method VARCHAR(64) NOT NULL,
    mode VARCHAR(16) NOT NULL,
    threshold FLOAT NOT NULL,
    scores JSON NOT NULL,
    flagged JSON NOT NULL
);
"""


def _dump(path: Path) -> dict[str, list[tuple]]:
    """Tum tablolarin ham (bayt duzeyinde) satirlari; rowid sirasiyla."""
    with sqlite3.connect(path) as conn:
        conn.text_factory = bytes
        names = [
            row[0].decode()
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            )
        ]
        return {
            name: conn.execute(f'SELECT * FROM "{name}" ORDER BY rowid').fetchall()
            for name in names
            if name not in {"alembic_version", "schema_version"}
        }


def _schema(path: Path) -> list[tuple]:
    with sqlite3.connect(path) as conn:
        return conn.execute(
            "SELECT type, name, sql FROM sqlite_master ORDER BY name"
        ).fetchall()


def _state(path: Path) -> tuple[list, list]:
    with sqlite3.connect(path) as conn:
        return (
            conn.execute("SELECT version_num FROM alembic_version").fetchall(),
            conn.execute("SELECT id, version FROM schema_version").fetchall(),
        )


def _v1_db(path: Path) -> None:
    with sqlite3.connect(path) as conn:
        conn.executescript(V1_SCHEMA)
        rows = [
            (str(uuid4()), "run", "2024-01-01T00:00:00+00:00", "[0.25, 0.75]", 0),
            (str(uuid4()), "run-ü", "2024-01-02T00:00:00+00:00", "[0.1]", 1),
        ]
        conn.executemany("INSERT INTO prediction_traces VALUES (?,?,?,?,?)", rows)
        conn.execute(
            "INSERT INTO prediction_ood_evaluations VALUES (?,?,?,?,?,?)",
            (rows[0][0], "mahalanobis", "flag", 3.5, "[1.0, 9.0]", "[false, true]"),
        )


def test_head_is_baseline() -> None:
    assert migrate.head_revision() == HEAD


def test_empty_db_to_head(tmp_path: Path) -> None:
    path = tmp_path / "t.db"
    assert migrate.upgrade_database(path) == migrate.SCHEMA_VERSION == 2
    assert _state(path) == ([(HEAD,)], [(1, 2)])
    names = {row[1] for row in _schema(path)}
    assert set(TABLES) | {"ix_prediction_traces_model_created"} <= names
    assert all(not rows for rows in _dump(path).values())


def test_v1_db_with_rows_to_head_preserves_rows(tmp_path: Path) -> None:
    path = tmp_path / "v1.db"
    _v1_db(path)
    before = _dump(path)

    assert migrate.upgrade_database(path) == 2
    after = _dump(path)
    assert _state(path) == ([(HEAD,)], [(1, 2)])

    # Eski sutunlar bayt bayt ayni; yeni sutunlar yalnizca sona NULL eklenir.
    assert set(before) <= set(after)
    for table, rows in before.items():
        assert [row[: len(rows[0])] for row in after[table]] == rows
        assert all(value is None for row in after[table] for value in row[len(rows[0]):])
    assert after["prediction_feedback"] == after["prediction_inputs"] == []

    # Yukseltilmis veritabani depo ile calisir.
    store = PredictionTraceStore(path)
    try:
        request_id = before["prediction_traces"][0][0].decode()
        record = store.get(request_id)
        assert record["probabilities"] == pytest.approx([0.25, 0.75], abs=1e-6)
        assert record["ood"]["bundle_sha256"] is None
        store.add_feedback(request_id, 0, 1)
    finally:
        store.close()


def test_v2_db_to_head_only_stamps(tmp_path: Path) -> None:
    path = tmp_path / "v2.db"
    store = PredictionTraceStore(path)
    request_id = str(uuid4())
    store.save(request_id, "run", [0.3], model_sha256=SHA)
    store.close()
    # Alembic oncesi v2 veritabani: schema_version var, alembic_version yok.
    with sqlite3.connect(path) as conn:
        conn.execute("DROP TABLE alembic_version")
        stamp_before = conn.execute("SELECT * FROM schema_version").fetchall()
    schema_before, rows_before = _schema(path), _dump(path)

    assert migrate.upgrade_database(path) == 2
    assert _dump(path) == rows_before
    assert [r for r in _schema(path) if "alembic" not in r[1]] == schema_before
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT * FROM schema_version").fetchall() == stamp_before
    assert _state(path)[0] == [(HEAD,)]


def test_upgrade_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "v1.db"
    _v1_db(path)
    migrate.upgrade_database(path)
    schema, rows, state = _schema(path), _dump(path), _state(path)
    for _ in range(2):
        migrate.upgrade_database(path)
        PredictionTraceStore(path).close()
    assert (_schema(path), _dump(path), _state(path)) == (schema, rows, state)


def test_newer_schema_refused_without_writes(tmp_path: Path) -> None:
    path = tmp_path / "v1.db"
    _v1_db(path)
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE schema_version (id INTEGER PRIMARY KEY, version INTEGER, "
            "updated_at_utc TEXT)"
        )
        conn.execute("INSERT INTO schema_version VALUES (1, 3, 'x')")
    schema = _schema(path)
    with pytest.raises(migrate.SchemaVersionError, match="3"):
        migrate.upgrade_database(path)
    assert _schema(path) == schema  # hicbir DDL calismadi


def test_unknown_revision_refused(tmp_path: Path) -> None:
    path = tmp_path / "t.db"
    migrate.upgrade_database(path)
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE alembic_version SET version_num = '9999_future'")
    with pytest.raises(migrate.SchemaVersionError, match="9999_future"):
        PredictionTraceStore(path)


def test_failed_migration_rolls_back(tmp_path: Path) -> None:
    path = tmp_path / "v1.db"
    _v1_db(path)
    with sqlite3.connect(path) as conn:
        # Bozuk schema_version: tablolar/sutunlar eklendikten SONRA hata verir.
        conn.execute("CREATE TABLE schema_version (id INTEGER PRIMARY KEY)")
    schema, rows = _schema(path), _dump(path)
    with pytest.raises(Exception, match="version"):
        migrate.upgrade_database(path)
    # Onceki CREATE TABLE / ALTER / CREATE INDEX adimlari da geri alindi.
    assert _schema(path) == schema
    assert _dump(path) == rows


def test_cli_upgrade_and_check(tmp_path: Path, capsys) -> None:
    path = str(tmp_path / "cli.db")
    assert migrate.main(["check", "--db", path]) == 1
    assert migrate.main(["upgrade", "--db", path]) == 0
    assert migrate.main(["check", "--db", path]) == 0
    assert HEAD in capsys.readouterr().out
