"""Ingest a CSV file through a dataset schema contract.

python examples/ingest_dataset.py --csv data.csv --schema schema.json --out out/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from core_engine.data_pipeline.ingest import ingest_csv
from core_engine.data_pipeline.quality import DataQualityError
from core_engine.data_pipeline.schema import DatasetSchema, SchemaError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        schema = DatasetSchema.load(args.schema)
        manifest = ingest_csv(args.csv, schema, args.out)
    except DataQualityError as error:
        print(f"Data quality error: {error}")
        print(json.dumps(error.report.to_dict(), indent=2))
        return 1
    except (SchemaError, FileExistsError, FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")
        return 1
    print(f"Wrote {args.out} ({manifest['rows']} rows)")
    print(json.dumps(manifest["quality_summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
