"""Ingest CSV / JSON Lines / Parquet files through a dataset schema contract.

python examples/ingest_dataset.py --csv data.csv --schema schema.json --out out/
python examples/ingest_dataset.py --input a.csv b.jsonl c.parquet --schema s.json --out out/
python examples/ingest_dataset.py --input new.csv --out out/ --append [--schema s.json]

Several inputs are read in sorted path order into one dataset. ``--append``
adds only files whose SHA-256 is not yet recorded, as a new Parquet part.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from core_engine.data_pipeline.ingest import append_files, ingest_files
from core_engine.data_pipeline.quality import DataQualityError
from core_engine.data_pipeline.schema import DatasetSchema, SchemaError
from core_engine.security.integrity import IntegrityError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, action="append", default=[],
                        help="CSV input (repeatable; kept for compatibility)")
    parser.add_argument("--input", type=Path, nargs="+", default=[],
                        help="input files: .csv, .jsonl/.ndjson, .parquet")
    parser.add_argument("--schema", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--append", action="store_true",
                        help="add new files to an existing dataset directory")
    args = parser.parse_args()
    inputs = [*args.csv, *args.input]
    if not inputs:
        parser.error("give at least one --csv or --input file")
    if not args.append and args.schema is None:
        parser.error("--schema is required (except with --append)")
    try:
        schema = None if args.schema is None else DatasetSchema.load(args.schema)
        if args.append:
            manifest = append_files(args.out, inputs, schema)
            if "skipped_sources" in manifest:  # nothing new was written
                print(f"Nothing new; {args.out} unchanged ({manifest['rows']} rows)")
                return 0
            last = manifest["append_history"][-1]
            if last["skipped_sources"]:
                print(f"Skipped already ingested: {', '.join(last['skipped_sources'])}")
            print(f"Appended {last['part']} to {args.out} "
                  f"({manifest['rows']} rows total)")
            print(json.dumps(last["quality_summary"], indent=2))
            return 0
        manifest = ingest_files(inputs, schema, args.out)
    except DataQualityError as error:
        print(f"Data quality error: {error}")
        print(json.dumps(error.report.to_dict(), indent=2))
        return 1
    except (SchemaError, FileExistsError, FileNotFoundError, ValueError,
            IntegrityError) as error:
        print(f"Error: {error}")
        return 1
    print(f"Wrote {args.out} ({manifest['rows']} rows)")
    print(json.dumps(manifest["quality_summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
