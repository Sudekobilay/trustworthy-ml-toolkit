"""Alembic ortamı: iz (trace) SQLite veritabanı için.

Yalnızca core_engine.tracing.migrate üzerinden çalıştırılır; bağlantı
config.attributes["connection"] ile verilir ve tüm migration'lar tek
transaction (BEGIN IMMEDIATE) içinde uygulanır. Böylece "daha yeni şemayı
reddet" kontrolü atlanamaz. CLI: python -m core_engine.tracing.migrate
"""

from __future__ import annotations

from alembic import context

config = context.config

if context.is_offline_mode():
    raise SystemExit("Offline (SQL üretme) modu desteklenmez.")

connection = config.attributes.get("connection")
if connection is None:
    raise SystemExit(
        "Bu migration'ları 'python -m core_engine.tracing.migrate upgrade "
        "--db PATH' ile çalıştırın."
    )

context.configure(
    connection=connection,
    target_metadata=None,
    transaction_per_migration=False,
)
with context.begin_transaction():
    context.run_migrations()
