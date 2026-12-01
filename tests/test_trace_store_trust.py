"""Tahmin kaydında trust (güven) kararı testleri."""

import sqlite3
from pathlib import Path
from uuid import uuid4

import pytest

from core_engine.tracing.store import PredictionTraceStore


def _trust(statuses: list[str]) -> dict[str, object]:
    return {
        "policy": "probability_margin_v1",
        "abstain_margin": 0.10,
        "reliable_margin": 0.30,
        "statuses": statuses,
    }


def _read_trust(path: Path, request_id: str) -> tuple | None:
    with sqlite3.connect(path) as connection:
        return connection.execute(
            "SELECT policy, abstain_margin, reliable_margin, statuses "
            "FROM prediction_trust_evaluations WHERE request_id = ?",
            (request_id,),
        ).fetchone()


def test_trust_is_saved_with_thresholds(tmp_path: Path) -> None:
    path = tmp_path / "traces.db"
    request_id = str(uuid4())
    store = PredictionTraceStore(path)
    try:
        store.save(
            request_id, "model-v1", [0.9, 0.55], trust=_trust(["reliable", "abstain"])
        )
    finally:
        store.close()
    row = _read_trust(path, request_id)
    assert row is not None
    assert row[:3] == ("probability_margin_v1", 0.10, 0.30)
    assert row[3] == '["reliable", "abstain"]'


def test_no_trust_means_no_trust_row(tmp_path: Path) -> None:
    path = tmp_path / "traces.db"
    request_id = str(uuid4())
    store = PredictionTraceStore(path)
    try:
        store.save(request_id, "model-v1", [0.9])
        assert store.get(request_id) is not None
    finally:
        store.close()
    assert _read_trust(path, request_id) is None


@pytest.mark.parametrize(
    "bad",
    [
        _trust(["reliable", "reliable"]),
        _trust(["maybe"]),
        {**_trust(["reliable"]), "abstain_margin": 0.7},
        {**_trust(["reliable"]), "extra": 1},
    ],
)
def test_invalid_trust_is_rejected_and_nothing_saved(
    tmp_path: Path, bad: dict[str, object]
) -> None:
    path = tmp_path / "traces.db"
    request_id = str(uuid4())
    store = PredictionTraceStore(path)
    try:
        with pytest.raises(ValueError):
            store.save(request_id, "model-v1", [0.9], trust=bad)
        assert store.get(request_id) is None
    finally:
        store.close()


def test_old_database_gets_trust_table_without_losing_rows(tmp_path: Path) -> None:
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
        assert store.get(old_id) is not None
        new_id = str(uuid4())
        store.save(new_id, "model-v2", [0.6], trust=_trust(["uncertain"]))
    finally:
        store.close()

    assert _read_trust(path, old_id) is None
    assert _read_trust(path, new_id) is not None