"""CSV -> validated Parquet ingestion with schema, quality report and manifest."""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from core_engine.data_pipeline.quality import (
    QualityReport,
    check_columns,
    finalize,
    new_report,
    output_arrow_schema,
    process_batch,
)
from core_engine.data_pipeline.schema import DatasetSchema
from core_engine.security.integrity import (
    IntegrityError,
    build_manifest,
    sha256_file,
    verify_manifest,
)

SCHEMA_FILE = "schema.json"
QUALITY_FILE = "quality_report.json"
MANIFEST_FILE = "dataset_manifest.json"
MANIFEST_FORMAT_VERSION = 1


def parquet_filename(schema: DatasetSchema) -> str:
    return f"{schema.name}_v{schema.version}.parquet"


def _write_json(path: Path, data: object) -> None:
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _read_header(csv_path: Path) -> list[str]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle), None)
    if not header:
        raise ValueError(f"CSV has no header: {csv_path}")
    if len(set(header)) != len(header):
        raise ValueError("CSV header contains duplicate column names.")
    return header


def _check_out_dir(out_dir: Path) -> None:
    if out_dir.exists():
        if not out_dir.is_dir() or any(out_dir.iterdir()):
            raise FileExistsError(f"Output directory is not empty: {out_dir}")


def write_dataset_manifest(
    directory: Path,
    parquet_name: str,
    schema: DatasetSchema,
    quality: dict[str, object] | None,
    source: Path | None = None,
) -> dict[str, object]:
    """Write ``dataset_manifest.json`` for files already in ``directory``."""
    files = [parquet_name, SCHEMA_FILE]
    if (directory / QUALITY_FILE).exists():
        files.append(QUALITY_FILE)
    metadata = pq.read_metadata(directory / parquet_name)
    manifest = {
        "format_version": MANIFEST_FORMAT_VERSION,
        "parquet_file": parquet_name,
        "parquet_sha256": sha256_file(directory / parquet_name),
        "rows": metadata.num_rows,
        "row_groups": metadata.num_row_groups,
        "columns": list(metadata.schema.to_arrow_schema().names),
        "schema_name": schema.name,
        "schema_version": schema.version,
        "schema_sha256": schema.schema_sha256,
        "source_file": None if source is None else source.name,
        "source_sha256": None if source is None else sha256_file(source),
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "quality_summary": quality,
        "files": build_manifest(directory, files),
    }
    _write_json(directory / MANIFEST_FILE, manifest)
    return manifest


def ingest_csv(
    csv_path: str | Path,
    schema: DatasetSchema,
    out_dir: str | Path,
    *,
    block_size: int = 1 << 20,
    row_group_size: int = 100_000,
    compression: str = "snappy",
) -> dict[str, object]:
    """Stream a CSV through the schema contract into ``out_dir``.

    Fails closed: refuses a non-empty ``out_dir``; output is built in a
    staging directory and only moved into place after full success.
    """
    csv_path = Path(csv_path)
    out_dir = Path(out_dir)
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    _check_out_dir(out_dir)

    header = _read_header(csv_path)
    report: QualityReport = new_report(schema)
    check_columns(header, schema, report)

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{out_dir.name}.", suffix=".staging",
                         dir=out_dir.parent)
    )
    try:
        parquet_name = parquet_filename(schema)
        reader = pacsv.open_csv(
            csv_path,
            read_options=pacsv.ReadOptions(block_size=block_size),
            convert_options=pacsv.ConvertOptions(
                column_types={name: pa.string() for name in header},
                strings_can_be_null=False,
            ),
        )
        with pq.ParquetWriter(
            staging / parquet_name,
            schema=output_arrow_schema(schema),
            compression=compression,
        ) as writer:
            for batch in reader:
                clean = process_batch(batch, schema, report)
                if clean.num_rows:
                    writer.write_table(clean, row_group_size=row_group_size)
        finalize(report)

        schema.save(staging / SCHEMA_FILE)
        _write_json(staging / QUALITY_FILE, report.to_dict())
        manifest = write_dataset_manifest(
            staging, parquet_name, schema, report.summary(), source=csv_path
        )

        _check_out_dir(out_dir)
        if out_dir.exists():
            out_dir.rmdir()
        staging.rename(out_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return manifest


def verify_dataset(out_dir: str | Path) -> dict[str, object]:
    """Recompute all hashes; raise IntegrityError on any mismatch."""
    out_dir = Path(out_dir)
    try:
        manifest = json.loads((out_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise IntegrityError(f"Cannot read dataset manifest: {error}") from error
    if not isinstance(manifest, dict) or manifest.get(
        "format_version"
    ) != MANIFEST_FORMAT_VERSION:
        raise IntegrityError("Unsupported dataset manifest.")

    files = manifest.get("files")
    parquet_name = manifest.get("parquet_file")
    if not isinstance(files, dict) or not isinstance(files.get("files"), dict):
        raise IntegrityError("Dataset manifest has no file hashes.")
    expected = list(files["files"])
    if parquet_name not in expected or SCHEMA_FILE not in expected:
        raise IntegrityError("Dataset manifest is incomplete.")
    verify_manifest(out_dir, files, expected)

    if sha256_file(out_dir / parquet_name) != manifest.get("parquet_sha256"):
        raise IntegrityError("Parquet SHA-256 mismatch.")
    schema = DatasetSchema.load(out_dir / SCHEMA_FILE)
    if schema.schema_sha256 != manifest.get("schema_sha256"):
        raise IntegrityError("Schema SHA-256 mismatch.")
    if pq.read_metadata(out_dir / parquet_name).num_rows != manifest.get("rows"):
        raise IntegrityError("Row count mismatch.")
    return manifest
