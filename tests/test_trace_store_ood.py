"""OOD sonuçlarının kalıcı kaydı, rollback ve geriye uyumluluk testleri."""

import sqlite3
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from core_engine.tracing.store import PredictionTraceStore


def _ood(scores: list[float], flagged: list[bool]) -> dict[str, object]:
    return {
        "method": "squared_mahalanobis",
        "mode": "warn",
        "threshold": 9.5,
        "scores": scores,
        "flagged": flagged,
        "bundle_sha256": "a" * 64,
    }


def test_ood_survives_store_reopening(tmp_path: Path) -> None:
    """OOD sonucu kapatıp açınca aynen geri okunmalı."""
    path = tmp_path / "traces.db"
    request_id = str(uuid4())
    ood = _ood([1.25, 12.0], [False, True])

    store = PredictionTraceStore(path)
    try:
        store.save(request_id, "model-v1", [0.2, 0.8], ood=ood)
    finally:
        store.close()

    reopened = PredictionTraceStore(path)
    try:
        trace = reopened.get(request_id)
        assert trace is not None
        assert trace["probabilities"] == [0.2, 0.8]
        assert trace["ood"] == ood
    finally:
        reopened.close()


def test_legacy_database_keeps_rows_and_reads_ood_as_none(tmp_path: Path) -> None:
    """OOD tablosu olmayan eski veritabanı silinmeden çalışmaya devam etmeli."""
    path = tmp_path / "legacy.db"
    old_id = str(uuid4())

    # Eski sürümün oluşturduğu şemayı elle kur.
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE prediction_traces ("
            "request_id VARCHAR(36) PRIMARY KEY, artifact_id VARCHAR(128) NOT NULL,"
            " created_at_utc VARCHAR(40) NOT NULL, probabilities JSON NOT NULL,"
            " calibrated BOOLEAN NOT NULL)"
        )
        connection.execute(
            "INSERT INTO prediction_traces VALUES (?, ?, ?, ?, ?)",
            (old_id, "old-model", "2026-11-20T10:00:00+00:00", "[0.4]", 0),
        )
    connection.close()

    store = PredictionTraceStore(path)
    try:
        old = store.get(old_id)
        assert old is not None
        assert old["artifact_id"] == "old-model"
        assert old["ood"] is None

        # Yeni tablo eklendi; yeni kayıt OOD ile yazılabiliyor.
        new_id = str(uuid4())
        store.save(new_id, "model-v1", [0.7], ood=_ood([3.0], [False]))
        assert store.get(new_id)["ood"]["scores"] == [3.0]
        assert store.get(old_id) is not None
    finally:
        store.close()


def test_failed_ood_insert_rolls_back_prediction(tmp_path: Path) -> None:
    """OOD satırı yazılamazsa tahmin satırı da kalıcı olmamalı."""
    store = PredictionTraceStore(tmp_path / "traces.db")
    request_id = str(uuid4())

    try:
        # Aynı request_id ile önceden OOD satırı koyarak ikinci insert'i
        # gerçek bir veritabanı hatasıyla başarısız kıl.
        with store._engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO prediction_ood_evaluations "
                    "(request_id, method, mode, threshold, scores, flagged) "
                    "VALUES (:id, 'x', 'warn', 1.0, '[0.0]', '[false]')"
                ),
                {"id": request_id},
            )

        with pytest.raises(IntegrityError):
            store.save(request_id, "model-v1", [0.5], ood=_ood([0.1], [False]))

        assert store.get(request_id) is None
    finally:
        store.close()


@pytest.mark.parametrize(
    "ood",
    [
        _ood([1.0], [False, True]),
        _ood([1.0, 2.0], [False]),
        _ood([float("nan"), 1.0], [False, False]),
        _ood([-1.0, 1.0], [False, False]),
        _ood([1.0, 1.0], [0, 1]),
        {**_ood([1.0, 1.0], [False, False]), "bundle_sha256": "not-a-hash"},
        {**_ood([1.0, 1.0], [False, False]), "extra": 1},
        {"method": "x", "mode": "warn", "threshold": 1.0, "scores": [1.0, 1.0]},
    ],
)
def test_invalid_ood_is_rejected_and_nothing_saved(
    tmp_path: Path, ood: dict[str, object]
) -> None:
    store = PredictionTraceStore(tmp_path / "traces.db")
    request_id = str(uuid4())

    try:
        with pytest.raises((ValueError, TypeError)):
            store.save(request_id, "model-v1", [0.2, 0.8], ood=ood)

        assert store.get(request_id) is None
    finally:
        store.close()


def test_ood_without_bundle_identity_reads_as_none(tmp_path: Path) -> None:
    """Kimlik verilmeyen OOD sonucu kaydedilir, kimlik None okunur."""
    store = PredictionTraceStore(tmp_path / "traces.db")
    request_id = str(uuid4())
    ood = _ood([1.0], [False])
    del ood["bundle_sha256"]

    try:
        store.save(request_id, "model-v1", [0.3], ood=ood)
        assert store.get(request_id)["ood"]["bundle_sha256"] is None
    finally:
        store.close()


def test_old_ood_table_gets_identity_column_without_losing_rows(
    tmp_path: Path,
) -> None:
    """bundle_sha256 sütunu olmayan OOD tablosu veri silinmeden güncellenmeli."""
    path = tmp_path / "older.db"
    old_id = str(uuid4())

    # Önceki adımın oluşturduğu şema: OOD tablosu var ama kimlik sütunu yok.
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE prediction_traces ("
            "request_id VARCHAR(36) PRIMARY KEY, artifact_id VARCHAR(128) NOT NULL,"
            " created_at_utc VARCHAR(40) NOT NULL, probabilities JSON NOT NULL,"
            " calibrated BOOLEAN NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE prediction_ood_evaluations ("
            "request_id VARCHAR(36) PRIMARY KEY"
            " REFERENCES prediction_traces (request_id),"
            " method VARCHAR(64) NOT NULL, mode VARCHAR(16) NOT NULL,"
            " threshold FLOAT NOT NULL, scores JSON NOT NULL, flagged JSON NOT NULL)"
        )
        connection.execute(
            "INSERT INTO prediction_traces VALUES (?, ?, ?, ?, ?)",
            (old_id, "old-model", "2026-11-29T10:00:00+00:00", "[0.4]", 0),
        )
        connection.execute(
            "INSERT INTO prediction_ood_evaluations VALUES (?, ?, ?, ?, ?, ?)",
            (old_id, "squared_mahalanobis", "warn", 9.5, "[2.0]", "[false]"),
        )
    connection.close()

    store = PredictionTraceStore(path)
    try:
        old = store.get(old_id)
        assert old["ood"]["scores"] == [2.0]
        assert old["ood"]["bundle_sha256"] is None

        new_id = str(uuid4())
        store.save(new_id, "model-v1", [0.6], ood=_ood([1.0], [False]))
        assert store.get(new_id)["ood"]["bundle_sha256"] == "a" * 64
    finally:
        store.close()

    # İkinci açılışta sütun zaten var; tekrar eklemeye çalışmamalı.
    PredictionTraceStore(path).close()
