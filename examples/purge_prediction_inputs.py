"""Saklama süresini aşan prediction_inputs satırlarını sil (yalnızca bunları).

Örnek:
  python examples/purge_prediction_inputs.py --db artifacts/traces.db --days 30 --yes

Tahmin, OOD, trust ve geri bildirim kayıtlarına dokunulmaz. Silmeden önce
veritabanı dosyasının yedeği alınır (<db>.backup-<zaman>). --yes olmadan
yalnızca sayılar yazdırılır, hiçbir şey silinmez. Otomatik çalışmaz.
"""

from __future__ import annotations

import argparse
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

from core_engine.tracing.store import PredictionTraceStore


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--days", type=int, default=None)
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()

    db = args.db or Path(os.environ.get("ML_TRACE_DB", ""))
    days = args.days or int(os.environ.get("ML_INPUT_RETENTION_DAYS", "0") or 0)
    if not str(db) or not db.is_file():
        parser.error("--db (veya ML_TRACE_DB) var olan bir dosya olmalı.")
    if days <= 0:
        parser.error("--days (veya ML_INPUT_RETENTION_DAYS) pozitif olmalı.")

    now = datetime.now(UTC)
    store = PredictionTraceStore(db)
    try:
        total, old = store.count_inputs_older_than(days, now)
        print(f"Girdi satiri: {total} | {days} gunden eski: {old}")
        if not args.yes:
            print("Silinmedi. Silmek icin --yes verin.")
            return
        backup = db.with_name(f"{db.name}.backup-{now.strftime('%Y%m%dT%H%M%SZ')}")
        store.close()
        shutil.copy2(db, backup)
        print(f"YEDEK: {backup}")
        deleted = store.purge_inputs_older_than(days, now)
        print(f"Silinen girdi satiri: {deleted}")
    finally:
        store.close()


if __name__ == "__main__":
    main()
