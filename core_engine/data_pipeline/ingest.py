"""CSV / JSON Lines / Parquet -> validated Parquet ingestion with schema, quality report and manifest."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.json as pajson
import pyarrow.parquet as pq

from core_engine.data_pipeline.quality import (
    QualityReport,
    add_profile,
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


SOURCE_FORMATS = {".csv": "csv", ".jsonl": "jsonl", ".ndjson": "jsonl",
                  ".parquet": "parquet"}


def source_format(path: Path) -> str:
    try:
        return SOURCE_FORMATS[path.suffix.lower()]
    except KeyError:
        raise ValueError(
            f"Unsupported input format {path.suffix!r} ({path.name}); "
            "use .csv, .jsonl/.ndjson or .parquet."
        ) from None


def part_filename(schema: DatasetSchema, index: int) -> str:
    """Part 0 keeps the historic single-file name; appends add numbered parts."""
    if index == 0:
        return parquet_filename(schema)
    return f"{schema.name}_v{schema.version}.part-{index:04d}.parquet"


def part_quality_filename(index: int) -> str:
    return QUALITY_FILE if index == 0 else f"quality_report.part-{index:04d}.json"


def dataset_sha256(parts: list[dict[str, object]]) -> str:
    """Dataset identity: the Parquet SHA-256 for one part, else a hash over the
    ordered ``[file, sha256]`` list of all parts."""
    if len(parts) == 1:
        return str(parts[0]["sha256"])
    payload = json.dumps(
        [[p["file"], p["sha256"]] for p in parts], separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def manifest_parts(manifest: dict[str, object]) -> list[dict[str, object]]:
    """Ordered parts; old single-file manifests have exactly one implicit part."""
    parts = manifest.get("parts")
    if isinstance(parts, list) and parts:
        return parts  # type: ignore[return-value]
    return [{"file": manifest.get("parquet_file"),
             "sha256": manifest.get("parquet_sha256"),
             "rows": manifest.get("rows")}]


def _sorted_sources(paths: Iterable[str | Path]) -> list[Path]:
    sources = sorted((Path(p) for p in paths), key=lambda p: str(p))
    if not sources:
        raise ValueError("No input files given.")
    for path in sources:
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found: {path}")
        source_format(path)
    return sources


def _source_columns(path: Path, fmt: str) -> list[str]:
    if fmt == "csv":
        return _read_header(path)
    if fmt == "parquet":
        return list(pq.read_schema(path).names)
    return []  # JSON Lines: known after reading


def _parquet_batches(path: Path, batch_size: int):
    with pq.ParquetFile(path) as parquet_file:
        yield from parquet_file.iter_batches(batch_size=batch_size)


def _source_batches(path: Path, fmt: str, block_size: int):
    """Yield (column names, batches) for one source file."""
    if fmt == "csv":
        header = _read_header(path)
        reader = pacsv.open_csv(
            path,
            read_options=pacsv.ReadOptions(block_size=block_size),
            convert_options=pacsv.ConvertOptions(
                column_types={name: pa.string() for name in header},
                strings_can_be_null=False,
            ),
        )
        return header, reader
    if fmt == "parquet":
        return list(pq.read_schema(path).names), _parquet_batches(
            path, max(1, block_size // 16)
        )
    # JSON Lines: Arrow infers one type per key (whole file in memory).
    table = pajson.read_json(path)
    return list(table.column_names), table.to_batches(max_chunksize=1 << 16)


def _write_part(
    sources: list[Path],
    schema: DatasetSchema,
    target: Path,
    report: QualityReport,
    *,
    block_size: int,
    row_group_size: int,
    compression: str,
) -> list[dict[str, object]]:
    """Validate all ``sources`` (in order) into one Parquet file at ``target``."""
    records: list[dict[str, object]] = []
    extra: list[str] = []
    with pq.ParquetWriter(
        target, schema=output_arrow_schema(schema), compression=compression
    ) as writer:
        for path in sources:
            fmt = source_format(path)
            names, batches = _source_batches(path, fmt, block_size)
            check_columns(names, schema, report)
            extra += [n for n in report.extra_columns if n not in extra]
            before_total, before_valid = report.rows_total, report.rows_valid
            for batch in batches:
                clean = process_batch(batch, schema, report)
                if clean.num_rows:
                    writer.write_table(clean, row_group_size=row_group_size)
            records.append({
                "file": path.name,
                "format": fmt,
                "sha256": sha256_file(path),
                "rows_read": report.rows_total - before_total,
                "rows_valid": report.rows_valid - before_valid,
            })
    report.extra_columns = extra
    finalize(report)
    add_profile(report, target, schema)
    return records


def _check_unique_sources(records: list[dict[str, object]]) -> None:
    seen: dict[object, object] = {}
    for record in records:
        if record["sha256"] in seen:
            raise ValueError(
                f"Duplicate input content: {record['file']} has the same "
                f"SHA-256 as {seen[record['sha256']]}."
            )
        seen[record["sha256"]] = record["file"]


def write_dataset_manifest(
    directory: Path,
    parquet_name: str,
    schema: DatasetSchema,
    quality: dict[str, object] | None,
    source: Path | None = None,
    sources: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Write ``dataset_manifest.json`` for files already in ``directory``."""
    files = [parquet_name, SCHEMA_FILE]
    if (directory / QUALITY_FILE).exists():
        files.append(QUALITY_FILE)
    metadata = pq.read_metadata(directory / parquet_name)
    parquet_sha = sha256_file(directory / parquet_name)
    # source_file/source_sha256 keep their meaning: set only for one source.
    if sources is not None and len(sources) == 1:
        single_name, single_sha = sources[0]["file"], sources[0]["sha256"]
    elif source is not None:
        single_name, single_sha = source.name, sha256_file(source)
    else:
        single_name = single_sha = None
    parts = [{"file": parquet_name, "sha256": parquet_sha,
              "rows": metadata.num_rows}]
    manifest = {
        "format_version": MANIFEST_FORMAT_VERSION,
        "parquet_file": parquet_name,
        "parquet_sha256": parquet_sha,
        "rows": metadata.num_rows,
        "row_groups": metadata.num_row_groups,
        "columns": list(metadata.schema.to_arrow_schema().names),
        "schema_name": schema.name,
        "schema_version": schema.version,
        "schema_sha256": schema.schema_sha256,
        "source_file": single_name,
        "source_sha256": single_sha,
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "quality_summary": quality,
        "files": build_manifest(directory, files),
    }
    if sources is not None:
        for record in sources:
            record["part"] = parquet_name
        manifest.update({
            "sources": sources,
            "parts": parts,
            "dataset_sha256": dataset_sha256(parts),
            "append_history": [],
        })
    _write_json(directory / MANIFEST_FILE, manifest)
    return manifest


def ingest_files(
    paths: Iterable[str | Path],
    schema: DatasetSchema,
    out_dir: str | Path,
    *,
    block_size: int = 1 << 20,
    row_group_size: int = 100_000,
    compression: str = "snappy",
) -> dict[str, object]:
    """Ingest one or more CSV / JSON Lines / Parquet files into ``out_dir``.

    Inputs are processed in sorted path order into one Parquet file. Fails
    closed: refuses a non-empty ``out_dir`` or two inputs with identical
    content; output is built in a staging directory and moved into place
    only after full success.
    """
    sources = _sorted_sources(paths)
    out_dir = Path(out_dir)
    _check_out_dir(out_dir)
    report: QualityReport = new_report(schema)
    for path in sources:  # fail fast on missing columns before any work
        names = _source_columns(path, source_format(path))
        if names:
            check_columns(names, schema, report)

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{out_dir.name}.", suffix=".staging",
                         dir=out_dir.parent)
    )
    try:
        report = new_report(schema)
        parquet_name = parquet_filename(schema)
        records = _write_part(
            sources, schema, staging / parquet_name, report,
            block_size=block_size, row_group_size=row_group_size,
            compression=compression,
        )
        _check_unique_sources(records)

        schema.save(staging / SCHEMA_FILE)
        _write_json(staging / QUALITY_FILE, report.to_dict())
        manifest = write_dataset_manifest(
            staging, parquet_name, schema, report.summary(), sources=records
        )

        _check_out_dir(out_dir)
        if out_dir.exists():
            out_dir.rmdir()
        staging.rename(out_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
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
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    return ingest_files(
        [csv_path], schema, out_dir, block_size=block_size,
        row_group_size=row_group_size, compression=compression,
    )


def _atomic_write_json(path: Path, data: object) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        _write_json(tmp, data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def append_files(
    dataset_dir: str | Path,
    paths: Iterable[str | Path],
    schema: DatasetSchema | None = None,
    *,
    block_size: int = 1 << 20,
    row_group_size: int = 100_000,
    compression: str = "snappy",
) -> dict[str, object]:
    """Append new source files to an existing ingested dataset.

    The dataset is verified first. Sources whose SHA-256 is already recorded
    (or repeated in ``paths``) are skipped. New rows go into ONE new Parquet
    part; existing files are never modified. The part and its quality report
    are written under temporary names and renamed into place, then the
    manifest is replaced atomically (``os.replace``). If anything fails
    before that replace, the dataset is unchanged (an unreferenced leftover
    part file is ignored by verification and never reused).
    Returns the new manifest (unchanged manifest if nothing was new).
    """
    root = Path(dataset_dir)
    manifest = verify_dataset(root)
    stored = DatasetSchema.load(root / SCHEMA_FILE)
    if schema is not None and schema.schema_sha256 != stored.schema_sha256:
        raise ValueError("Schema differs from the dataset's schema.json.")
    schema = stored

    parts = [dict(p) for p in manifest_parts(manifest)]
    old_sources = manifest.get("sources")
    if not isinstance(old_sources, list):
        old_sources = []
        if manifest.get("source_sha256"):
            old_sources = [{"file": manifest.get("source_file"), "format": "csv",
                            "sha256": manifest.get("source_sha256"),
                            "rows_read": None, "rows_valid": None,
                            "part": manifest.get("parquet_file")}]
    seen = {s.get("sha256") for s in old_sources}
    new_sources: list[Path] = []
    skipped: list[str] = []
    for path in _sorted_sources(paths):
        digest = sha256_file(path)
        if digest in seen:
            skipped.append(path.name)
            continue
        seen.add(digest)
        new_sources.append(path)
    if not new_sources:
        manifest["skipped_sources"] = skipped
        return manifest

    index = len(parts)
    while (root / part_filename(schema, index)).exists() or (
        root / part_quality_filename(index)
    ).exists():
        index += 1  # leftover from an interrupted append: never reuse
    part_name = part_filename(schema, index)
    quality_name = part_quality_filename(index)
    tmp_part = root / f".{part_name}.{os.getpid()}.tmp"
    tmp_quality = root / f".{quality_name}.{os.getpid()}.tmp"
    created: list[Path] = []
    try:
        report = new_report(schema)
        records = _write_part(
            new_sources, schema, tmp_part, report, block_size=block_size,
            row_group_size=row_group_size, compression=compression,
        )
        _write_json(tmp_quality, report.to_dict())
        for record in records:
            record["part"] = part_name
        os.replace(tmp_part, root / part_name)
        created.append(root / part_name)
        os.replace(tmp_quality, root / quality_name)
        created.append(root / quality_name)

        metadata = pq.read_metadata(root / part_name)
        parts.append({"file": part_name, "sha256": sha256_file(root / part_name),
                      "rows": metadata.num_rows})
        history = list(manifest.get("append_history") or [])
        files = [*(str(p["file"]) for p in parts), SCHEMA_FILE]
        if QUALITY_FILE in manifest["files"]["files"]:  # type: ignore[index]
            files.append(QUALITY_FILE)
        files += [str(h["quality_file"]) for h in history] + [quality_name]
        history.append({
            "part": part_name,
            "quality_file": quality_name,
            "rows": metadata.num_rows,
            "sources": [r["sha256"] for r in records],
            "skipped_sources": skipped,
            "quality_summary": report.summary(),
            "appended_at_utc": datetime.now(timezone.utc).isoformat(
                timespec="seconds"),
        })
        updated = dict(manifest)
        updated.update({
            "rows": sum(int(p["rows"]) for p in parts),
            "row_groups": int(manifest.get("row_groups") or 0)
            + metadata.num_row_groups,
            "sources": [*old_sources, *records],
            "parts": parts,
            "dataset_sha256": dataset_sha256(parts),
            "append_history": history,
            "files": build_manifest(root, files),
        })
        _atomic_write_json(root / MANIFEST_FILE, updated)
        created.clear()
    finally:
        for leftover in (tmp_part, tmp_quality, *created):
            if leftover.exists():
                leftover.unlink()
    return updated


def verify_dataset(out_dir: str | Path) -> dict[str, object]:
    """Recompute all hashes; raise IntegrityError on any mismatch.

    Works for single-file manifests (no ``parts``) and multi-part manifests
    (every part listed in order, each hash checked, ``dataset_sha256``
    recomputed over the ordered parts).
    """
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
    parts = manifest_parts(manifest)
    if not all(isinstance(p, dict) for p in parts) or parts[0].get(
        "file"
    ) != parquet_name:
        raise IntegrityError("Dataset parts are inconsistent.")
    if any(p.get("file") not in expected for p in parts):
        raise IntegrityError("Dataset manifest is incomplete.")
    verify_manifest(out_dir, files, expected)

    if sha256_file(out_dir / parquet_name) != manifest.get("parquet_sha256"):
        raise IntegrityError("Parquet SHA-256 mismatch.")
    schema = DatasetSchema.load(out_dir / SCHEMA_FILE)
    if schema.schema_sha256 != manifest.get("schema_sha256"):
        raise IntegrityError("Schema SHA-256 mismatch.")
    total = 0
    for part in parts:
        path = out_dir / str(part.get("file"))
        if "parts" in manifest and (
            files["files"].get(part.get("file")) != part.get("sha256")
        ):
            raise IntegrityError(f"Part SHA-256 mismatch: {part.get('file')}")
        rows = pq.read_metadata(path).num_rows
        if "parts" in manifest and rows != part.get("rows"):
            raise IntegrityError(f"Row count mismatch: {part.get('file')}")
        total += rows
    if total != manifest.get("rows"):
        raise IntegrityError("Row count mismatch.")
    if "dataset_sha256" in manifest and manifest.get(
        "dataset_sha256"
    ) != dataset_sha256(parts):
        raise IntegrityError("Dataset SHA-256 mismatch.")
    return manifest
