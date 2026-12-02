"""Faz 1 depo testleri: eski şema, atomiklik, geri bildirim, girdiler, temizlik."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy.exc import SQLAlchemyError

from core_engine.tracing.store import (
    FeedbackConflictError,
    FeedbackTargetNotFoundError,
    PredictionTraceStore,
)

SHA = "a" * 64
INPUTS = [{"numerical": {"feature_1": 0.5, "feature_2": -0.5}, "categorical": {"category_id": 1}}]

LEGACY_SCHEMA = """
CREATE TABLE prediction_traces (
    request_id VARCHAR(36) NOT NULL PRIMARY KEY,
    artifact_id VARCHAR(128) NOT NULL,
    created_at_utc VARCHAR(40) NOT NULL,
    probabilities JSON NOT NULL,
    calibrated BOOLEAN NOT NULL,
    model_sha256 VARCHAR(64)
);
CREATE TABLE prediction_ood_evaluations (
    request_id VARCHAR(36) NOT NULL PRIMARY KEY
        REFERENCES prediction_traces (request_id),
    method VARCHAR(64) NOT NULL,
    mode VARCHAR(16) NOT NULL,
    threshold FLOAT NOT NULL,
    scores JSON NOT NULL,
    flagged JSON NOT NULL,
    bundle_sha256 VARCHAR(64)
);
CREATE TABLE prediction_trust_evaluations (
    request_id VARCHAR(36) NOT NULL PRIMARY KEY
        REFERENCES prediction_traces (request_id),
    policy VARCHAR(64) NOT NULL,
    abstain_margin FLOAT NOT NULL,
    reliable_margin FLOAT NOT NULL,
    statuses JSON NOT NULL
);
"""


def _legacy_db(path: Path) -> list[tuple]:
    with sqlite3.connect(path) as connection:
        connection.executescript(LEGACY_SCHEMA)
        connection.execute(
            "INSERT INTO prediction_traces VALUES (?, ?, ?, ?, ?, ?)",
            (str(uuid4()), "run", "2024-01-01T00:00:00+00:00", "[0.25, 0.75]", 0, SHA),
        )
        connection.execute(
            "INSERT INTO prediction_traces VALUES (?, ?, ?, ?, ?, ?)",
            (str(uuid4()), "run", "2024-01-02T00:00:00+00:00", "[0.5]", 1, None),
        )
        return connection.execute(
            "SELECT request_id, artifact_id, created_at_utc, probabilities, "
            "calibrated, model_sha256 FROM prediction_traces ORDER BY request_id"
        ).fetchall()


def test_legacy_database_is_extended_without_changing_rows(tmp_path: Path) -> None:
    path = tmp_path / "legacy.db"
    before = _legacy_db(path)
    store = PredictionTraceStore(path)
    store.close()
    with sqlite3.connect(path) as connection:
        after = connection.execute(
            "SELECT request_id, artifact_id, created_at_utc, probabilities, "
            "calibrated, model_sha256 FROM prediction_traces ORDER BY request_id"
        ).fetchall()
        calibration = connection.execute(
            "SELECT calibration_sha256 FROM prediction_traces"
        ).fetchall()
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        indexes = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='index'")
        }
    assert after == before
    assert calibration == [(None,), (None,)]
    assert {"prediction_feedback", "prediction_inputs"} <= tables
    assert "ix_prediction_traces_model_created" in indexes
    # Yeniden açmak da güvenli olmalı.
    PredictionTraceStore(path).close()


def test_inputs_failure_rolls_back_trace(tmp_path: Path) -> None:
    path = tmp_path / "t.db"
    store = PredictionTraceStore(path)
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TRIGGER fail_inputs BEFORE INSERT ON prediction_inputs "
            "BEGIN SELECT RAISE(ABORT, 'test'); END"
        )
    request_id = str(uuid4())
    with pytest.raises(SQLAlchemyError):
        store.save(request_id, "run", [0.4], model_sha256=SHA, inputs=INPUTS)
    assert store.get(request_id) is None
    store.close()


def test_inputs_are_stored_and_validated(tmp_path: Path) -> None:
    store = PredictionTraceStore(tmp_path / "t.db")
    request_id = str(uuid4())
    store.save(request_id, "run", [0.4], inputs=INPUTS)
    assert store.get(request_id, extended=True)["inputs"] == [
        {"numerical": {"feature_1": 0.5, "feature_2": -0.5}, "categorical": {"category_id": 1}}
    ]
    with pytest.raises(ValueError):
        store.save(str(uuid4()), "run", [0.4, 0.6], inputs=INPUTS)
    with pytest.raises(ValueError):
        store.save(str(uuid4()), "run", [0.4], inputs=[{**INPUTS[0], "name": {}}])
    store.close()


def test_feedback_rules(tmp_path: Path) -> None:
    store = PredictionTraceStore(tmp_path / "t.db")
    request_id = str(uuid4())
    store.save(request_id, "run", [0.4, 0.6], model_sha256=SHA)
    stored = store.add_feedback(request_id, 1, 1, "manual")
    assert stored["model_sha256"] == SHA and stored["label"] == 1
    with pytest.raises(FeedbackConflictError):
        store.add_feedback(request_id, 1, 0)
    with pytest.raises(FeedbackTargetNotFoundError):
        store.add_feedback(request_id, 2, 0)
    with pytest.raises(FeedbackTargetNotFoundError):
        store.add_feedback(str(uuid4()), 0, 0)
    with pytest.raises(ValueError):
        store.add_feedback(request_id, 0, 2)
    values = store.labeled_values(10, SHA, None)
    assert values == {"records": 2, "probabilities": [0.6], "labels": [1]}
    store.close()


def test_purge_deletes_only_old_input_rows(tmp_path: Path) -> None:
    path = tmp_path / "t.db"
    store = PredictionTraceStore(path)
    old_id, new_id = str(uuid4()), str(uuid4())
    store.save(old_id, "run", [0.4], model_sha256=SHA, inputs=INPUTS)
    store.save(new_id, "run", [0.4], model_sha256=SHA, inputs=INPUTS)
    store.add_feedback(old_id, 0, 1)
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE prediction_inputs SET created_at_utc = ? WHERE request_id = ?",
            ((datetime.now(UTC) - timedelta(days=40)).isoformat(), old_id),
        )
    now = datetime.now(UTC)
    assert store.count_inputs_older_than(30, now) == (2, 1)
    assert store.purge_inputs_older_than(30, now) == 1
    assert store.get(old_id, extended=True)["inputs"] is None
    assert store.get(old_id) is not None
    assert store.get(new_id, extended=True)["inputs"] is not None
    with pytest.raises(FeedbackConflictError):
        store.add_feedback(old_id, 0, 0)
    with pytest.raises(ValueError):
        store.purge_inputs_older_than(0, now)
    store.close()


def test_recent_values_last_limits_records(tmp_path: Path) -> None:
    store = PredictionTraceStore(tmp_path / "t.db")
    for _ in range(3):
        store.save(str(uuid4()), "run", [0.1, 0.2, 0.3, 0.4], model_sha256=SHA)
    values = store.recent_values(6, SHA, False)
    assert len(values["probabilities"]) == 6
    assert values["requests"] == 2
    assert len(store.recent_values(1, SHA, False)["probabilities"]) == 1
    store.close()


def test_purge_script_requires_yes_and_backs_up(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    path = tmp_path / "t.db"
    store = PredictionTraceStore(path)
    store.save(str(uuid4()), "run", [0.4], inputs=INPUTS)
    store.close()
    script = Path(__file__).resolve().parents[1] / "examples" / "purge_prediction_inputs.py"
    root = str(script.parents[1])
    env = {**os.environ, "PYTHONPATH": root}
    dry = subprocess.run(
        [sys.executable, str(script), "--db", str(path), "--days", "1"],
        capture_output=True, text=True, env=env, check=True,
    )
    assert "Silinmedi" in dry.stdout
    assert not list(tmp_path.glob("t.db.backup-*"))
    done = subprocess.run(
        [sys.executable, str(script), "--db", str(path), "--days", "1", "--yes"],
        capture_output=True, text=True, env=env, check=True,
    )
    assert "Silinen girdi satiri: 0" in done.stdout
    assert len(list(tmp_path.glob("t.db.backup-*"))) == 1
