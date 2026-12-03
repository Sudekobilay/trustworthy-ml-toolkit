"""Baseline: Alembic öncesi şemanın (schema_version v2) birebir kopyası.

Revision ID: 0001_baseline
Revises:
Create Date: 2026-12-03

Bu revizyon üç durumu da veri silmeden/değiştirmeden ele alır:
  * boş veritabanı  -> tüm tablolar ve indeks oluşturulur, schema_version=2;
  * v1 (eski) veritabanı -> eksik tablo/sütun/indeks eklenir (nullable
    sütunlar, eski satırlarda NULL), schema_version tablosu eklenir;
  * v2 (güncel) veritabanı -> hiçbir DDL çalışmaz; yalnızca damgalanır.
DDL metinleri bilinçli olarak donduruldu: modeller sonradan değişse de bu
revizyon aynı şemayı üretir. Yeni değişiklikler yeni revizyonlarla yapılır.
"""

from __future__ import annotations

from datetime import datetime, timezone

import sqlalchemy as sa
from alembic import op

revision = "0001_baseline"
down_revision = None
branch_labels = None
depends_on = None

BASELINE_SCHEMA_VERSION = 2

# SQLAlchemy create_all çıktısıyla birebir aynı (sqlite_master.sql).
TABLES: dict[str, str] = {
    "prediction_traces": """
CREATE TABLE prediction_traces (
	request_id VARCHAR(36) NOT NULL, 
	artifact_id VARCHAR(128) NOT NULL, 
	created_at_utc VARCHAR(40) NOT NULL, 
	probabilities JSON NOT NULL, 
	calibrated BOOLEAN NOT NULL, 
	model_sha256 VARCHAR(64), 
	calibration_sha256 VARCHAR(64), 
	PRIMARY KEY (request_id)
)

""",
    "prediction_ood_evaluations": """
CREATE TABLE prediction_ood_evaluations (
	request_id VARCHAR(36) NOT NULL, 
	method VARCHAR(64) NOT NULL, 
	mode VARCHAR(16) NOT NULL, 
	threshold FLOAT NOT NULL, 
	scores JSON NOT NULL, 
	flagged JSON NOT NULL, 
	bundle_sha256 VARCHAR(64), 
	PRIMARY KEY (request_id), 
	FOREIGN KEY(request_id) REFERENCES prediction_traces (request_id)
)

""",
    "prediction_trust_evaluations": """
CREATE TABLE prediction_trust_evaluations (
	request_id VARCHAR(36) NOT NULL, 
	policy VARCHAR(64) NOT NULL, 
	abstain_margin FLOAT NOT NULL, 
	reliable_margin FLOAT NOT NULL, 
	statuses JSON NOT NULL, 
	PRIMARY KEY (request_id), 
	FOREIGN KEY(request_id) REFERENCES prediction_traces (request_id)
)

""",
    "prediction_feedback": """
CREATE TABLE prediction_feedback (
	id INTEGER NOT NULL, 
	request_id VARCHAR(36) NOT NULL, 
	record_index INTEGER NOT NULL, 
	label INTEGER NOT NULL, 
	source VARCHAR(64), 
	model_sha256 VARCHAR(64), 
	created_at_utc VARCHAR(40) NOT NULL, 
	PRIMARY KEY (id), 
	CONSTRAINT uq_feedback_record UNIQUE (request_id, record_index), 
	CONSTRAINT ck_feedback_label CHECK (label IN (0, 1)), 
	CONSTRAINT ck_feedback_index CHECK (record_index >= 0), 
	FOREIGN KEY(request_id) REFERENCES prediction_traces (request_id)
)

""",
    "prediction_inputs": """
CREATE TABLE prediction_inputs (
	request_id VARCHAR(36) NOT NULL, 
	record_index INTEGER NOT NULL, 
	numerical JSON NOT NULL, 
	categorical JSON NOT NULL, 
	created_at_utc VARCHAR(40) NOT NULL, 
	PRIMARY KEY (request_id, record_index), 
	FOREIGN KEY(request_id) REFERENCES prediction_traces (request_id)
)

""",
}

# v1 veritabanlarında sonradan eklenen nullable sütunlar (tablo, sütun, tip).
LATE_COLUMNS = (
    ("prediction_traces", "model_sha256", "VARCHAR(64)"),
    ("prediction_traces", "calibration_sha256", "VARCHAR(64)"),
    ("prediction_ood_evaluations", "bundle_sha256", "VARCHAR(64)"),
)

INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS ix_prediction_traces_model_created "
    "ON prediction_traces (model_sha256, created_at_utc)"
)

SCHEMA_VERSION_SQL = (
    "CREATE TABLE IF NOT EXISTS schema_version ("
    "id INTEGER PRIMARY KEY CHECK (id = 1), "
    "version INTEGER NOT NULL, "
    "updated_at_utc VARCHAR(40) NOT NULL)"
)


def _columns(bind, table: str) -> set[str]:
    rows = bind.exec_driver_sql(f'PRAGMA table_info("{table}")').fetchall()
    return {row[1] for row in rows}


def upgrade() -> None:
    bind = op.get_bind()
    existing = set(sa.inspect(bind).get_table_names())

    for name, ddl in TABLES.items():
        if name not in existing:
            bind.exec_driver_sql(ddl)

    for table, column, type_ in LATE_COLUMNS:
        if column not in _columns(bind, table):
            bind.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN {column} {type_}")

    bind.exec_driver_sql(INDEX_SQL)
    bind.exec_driver_sql(SCHEMA_VERSION_SQL)

    now = datetime.now(timezone.utc).isoformat()
    stored = bind.exec_driver_sql(
        "SELECT version FROM schema_version WHERE id = 1"
    ).scalar()
    if stored is None:
        bind.exec_driver_sql(
            "INSERT INTO schema_version (id, version, updated_at_utc) VALUES (1, ?, ?)",
            (BASELINE_SCHEMA_VERSION, now),
        )
    elif int(stored) < BASELINE_SCHEMA_VERSION:
        bind.exec_driver_sql(
            "UPDATE schema_version SET version = ?, updated_at_utc = ? "
            "WHERE id = 1 AND version < ?",
            (BASELINE_SCHEMA_VERSION, now, BASELINE_SCHEMA_VERSION),
        )


def downgrade() -> None:
    # Politika: yalnızca ileri migration. Geri dönüş = yedekten geri yükleme.
    raise NotImplementedError("Downgrade desteklenmez; yedekten geri yükleyin.")
