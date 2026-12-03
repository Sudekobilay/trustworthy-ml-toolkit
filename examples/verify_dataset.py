"""Verify a dataset directory produced by ingest_dataset.py."""

from __future__ import annotations

import argparse
from pathlib import Path

from core_engine.data_pipeline.ingest import verify_dataset
from core_engine.data_pipeline.schema import SchemaError
from core_engine.security.integrity import IntegrityError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        manifest = verify_dataset(args.directory)
    except (IntegrityError, SchemaError) as error:
        print(f"FAILED: {error}")
        return 1
    print(f"OK: {manifest['parquet_file']} rows={manifest['rows']}")
    parts = manifest.get("parts") or []
    if len(parts) > 1:
        print(f"parts={len(parts)} dataset_sha256={manifest['dataset_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
