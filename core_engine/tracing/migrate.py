"""İz (trace) veritabanı şema migration'ları (Alembic).

Uygulama ve PredictionTraceStore açılışta upgrade_database() çağırır; ayrıca
elle çalıştırmak için CLI:

    python -m core_engine.tracing.migrate upgrade --db PATH   # head'e yükselt
    python -m core_engine.tracing.migrate current --db PATH   # revizyonu göster
    python -m core_engine.tracing.migrate check --db PATH     # head değilse 1

Politika: yalnızca ileri migration (downgrade yok; geri dönüş yedekten).
Kod sürümünden yeni bir şema (schema_version > SCHEMA_VERSION veya bilinmeyen
Alembic revizyonu) açılmaz ve hiçbir şey yazılmaz (fail-closed).
Tüm migration'lar tek bir BEGIN IMMEDIATE transaction'ı içinde uygulanır:
ya hepsi ya hiçbiri; eşzamanlı açılışlar sıraya girer.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sqlalchemy import URL, Engine, create_engine, event, text

# schema_version tablosundaki sürüm (bkz. baseline revizyonu).
SCHEMA_VERSION = 2

_MIGRATIONS = "core_engine.tracing:migrations"


class SchemaVersionError(RuntimeError):
    """Veritabanı şeması bu kodun desteklediğinden daha yeni."""


def open_migration_engine(database_path: str | Path) -> Engine:
    """DDL dahil gerçek transaction kullanan SQLite motoru.

    pysqlite varsayılan olarak DDL öncesi BEGIN göndermez; bu yüzden
    BEGIN'i kendimiz (IMMEDIATE, yazma kilidiyle) veriyoruz.
    """
    path = Path(database_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        URL.create("sqlite", database=str(path)),
        connect_args={"timeout": 30},
    )

    @event.listens_for(engine, "connect")
    def _no_autobegin(dbapi_connection, _record) -> None:
        dbapi_connection.isolation_level = None

    @event.listens_for(engine, "begin")
    def _begin_immediate(connection) -> None:
        connection.exec_driver_sql("BEGIN IMMEDIATE")

    return engine


def _config(connection=None):
    try:
        from alembic.config import Config
    except ImportError as error:  # pragma: no cover - ortam kurulumu
        raise RuntimeError(
            "Trace veritabanı migration'ları için alembic gerekli: "
            "pip install 'trustworthy-ml-toolkit[storage]'"
        ) from error
    config = Config()
    config.set_main_option("script_location", _MIGRATIONS)
    if connection is not None:
        config.attributes["connection"] = connection
    return config


def head_revision() -> str:
    from alembic.script import ScriptDirectory

    return ScriptDirectory.from_config(_config()).get_current_head()


def _read_state(connection) -> tuple[int | None, str | None]:
    tables = {
        row[0]
        for row in connection.exec_driver_sql(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }
    version = None
    if "schema_version" in tables:
        value = connection.execute(text("SELECT MAX(version) FROM schema_version"))
        value = value.scalar()
        version = None if value is None else int(value)
    revision = None
    if "alembic_version" in tables:
        revision = connection.execute(
            text("SELECT version_num FROM alembic_version")
        ).scalar()
    return version, revision


def _guard(version: int | None, revision: str | None) -> None:
    from alembic.script import ScriptDirectory

    if version is not None and version > SCHEMA_VERSION:
        raise SchemaVersionError(
            f"Veritabanı şema sürümü {version}, bu kod en fazla "
            f"{SCHEMA_VERSION} destekliyor; daha yeni bir sürümle açın."
        )
    if revision is not None:
        script = ScriptDirectory.from_config(_config())
        if revision not in {rev.revision for rev in script.walk_revisions()}:
            raise SchemaVersionError(
                f"Veritabanı migration revizyonu '{revision}' bu kodda yok; "
                "daha yeni bir sürümle açın."
            )


def current_revision(database_path: str | Path) -> str | None:
    """Veritabanının Alembic revizyonu (yoksa None). Hiçbir şey yazmaz."""
    path = Path(database_path)
    if not path.exists():
        return None
    engine = create_engine(URL.create("sqlite", database=str(path.resolve())))
    try:
        with engine.connect() as connection:
            return _read_state(connection)[1]
    finally:
        engine.dispose()


def upgrade_database(database_path: str | Path) -> int:
    """Veritabanını head revizyonuna atomik olarak yükselt; schema_version döndür.

    Boş, v1 (eski) ve v2 veritabanlarını mevcut satırlara dokunmadan yükseltir.
    Zaten head'deyse yazma yapmaz.
    """
    from alembic import command

    engine = open_migration_engine(database_path)
    try:
        with engine.connect() as connection:
            version, revision = _read_state(connection)
        _guard(version, revision)
        if revision == head_revision():
            return int(version) if version is not None else SCHEMA_VERSION
        with engine.begin() as connection:
            # Kilit alındıktan sonra yeniden kontrol (eşzamanlı açılış).
            version, revision = _read_state(connection)
            _guard(version, revision)
            command.upgrade(_config(connection), "head")
            version, _ = _read_state(connection)
        return int(version)
    finally:
        engine.dispose()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["upgrade", "current", "check", "heads"])
    parser.add_argument("--db", help="SQLite yolu (varsayılan: ML_TRACE_DB)")
    args = parser.parse_args(argv)

    if args.command == "heads":
        print(head_revision())
        return 0

    import os

    db = args.db or os.environ.get("ML_TRACE_DB")
    if not db:
        parser.error("--db veya ML_TRACE_DB gerekli")
    try:
        if args.command == "upgrade":
            version = upgrade_database(db)
            print(f"{current_revision(db)} (schema_version={version})")
            return 0
        revision = current_revision(db)
        print(revision or "<none>")
        if args.command == "check":
            return 0 if revision == head_revision() else 1
        return 0
    except SchemaVersionError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
