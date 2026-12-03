"""Dataset versioning and data lineage for training runs.

Chain recorded by training (stored as ``report["lineage"]`` so it is covered
by the run's existing ``integrity_manifest.json``; bundle loaders check an
exact file list, so no new file is added to the run directory)::

    model artifact (integrity_manifest.json SHA-256 = registry model id)
      <- training config hash + preprocessing.json hash
      <- split record (per split: count + order-independent hash of ids)
      <- dataset (parquet SHA-256, schema SHA-256, source file SHA-256)

CLI::

    python -m core_engine.ml_engine.lineage show   --run-dir RUN [--json]
    python -m core_engine.ml_engine.lineage verify --run-dir RUN [--data-root DIR]

``verify`` exit codes: 0 every link verified, 1 a link is broken (the first
broken link is named), 2 nothing broken but some link was unverifiable
(e.g. dataset files are not available on this machine).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from core_engine.security.integrity import IntegrityError, sha256_file, verify_manifest

LINEAGE_FORMAT_VERSION = 1
RUN_FILES = ["model_state.pt", "preprocessing.json", "report.json"]
SPLITS = ("train", "validation", "test")
LINKS = (
    "model_artifact",
    "training_config",
    "preprocessing",
    "dataset",
    "schema",
    "split",
)


class LineageError(ValueError):
    """Malformed lineage record."""


def canonical_sha256(data: object) -> str:
    """SHA-256 of canonical (sorted, compact) JSON."""
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ids_sha256(record_ids: Iterable[int]) -> tuple[int, str]:
    """``(count, hash)`` of record ids, independent of their order."""
    ordered = sorted(int(r) for r in record_ids)
    digest = hashlib.sha256()
    for record_id in ordered:
        digest.update(f"{record_id}\n".encode("ascii"))
    return len(ordered), digest.hexdigest()


def compute_split_counts(
    dataset_for_split: Callable[[str], Iterable[dict[str, Any]]],
) -> dict[str, dict[str, object]]:
    """Per split ``{"count", "ids_sha256"}`` from datasets yielding batches."""
    result: dict[str, dict[str, object]] = {}
    for split in SPLITS:
        ids: list[int] = []
        for batch in dataset_for_split(split):
            ids.extend(int(v) for v in batch["record_id"].tolist())
        count, digest = ids_sha256(ids)
        result[split] = {"count": count, "ids_sha256": digest}
    return result


def compute_split_counts_single_pass(
    batches: Iterable[dict[str, Any]],
    assign: Callable[[int], str],
) -> dict[str, dict[str, object]]:
    """Same result as :func:`compute_split_counts` from one pass over all rows.

    ``assign`` maps a record id to its split name; the data is read once
    instead of once per split.
    """
    ids: dict[str, list[int]] = {split: [] for split in SPLITS}
    for batch in batches:
        for value in batch["record_id"].tolist():
            record_id = int(value)
            ids[assign(record_id)].append(record_id)
    result: dict[str, dict[str, object]] = {}
    for split in SPLITS:
        count, digest = ids_sha256(ids[split])
        result[split] = {"count": count, "ids_sha256": digest}
    return result


def config_sha256(report: dict[str, Any]) -> str:
    """Hash of everything that configures training and splitting."""
    return canonical_sha256(
        {
            "training_config": report.get("training_config"),
            "split_config": report.get("split_config"),
            "model_config": report.get("model_config"),
            "feature_names": report.get("feature_names"),
            "categorical_feature_names": report.get("categorical_feature_names"),
            "split_group_column": report.get("split_group_column"),
        }
    )


def split_record_sha256(split: dict[str, Any]) -> str:
    return canonical_sha256(split)


def build_lineage(
    report: dict[str, Any],
    preprocessing_path: Path,
    dataset: dict[str, Any],
    split: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the lineage record; ``report`` must already hold the configs."""
    return {
        "format_version": LINEAGE_FORMAT_VERSION,
        "training_config_sha256": config_sha256(report),
        "preprocessing_sha256": sha256_file(preprocessing_path),
        "dataset": dataset,
        "split": split,
        "split_sha256": split_record_sha256(split),
    }


def dataset_lineage_from_manifest(
    dataset_dir: Path, manifest: dict[str, Any]
) -> dict[str, Any]:
    """Dataset link for an ingested dataset directory."""
    from core_engine.data_pipeline.ingest import (
        MANIFEST_FILE,
        dataset_sha256,
        manifest_parts,
    )

    parts = manifest_parts(manifest)
    record: dict[str, Any] = {
        "kind": "ingested",
        "path": str(Path(dataset_dir).resolve()),
        "directory_name": Path(dataset_dir).resolve().name,
        "manifest_sha256": sha256_file(Path(dataset_dir) / MANIFEST_FILE),
        "parquet_file": manifest.get("parquet_file"),
        "parquet_sha256": manifest.get("parquet_sha256"),
        "rows": manifest.get("rows"),
        "schema_name": manifest.get("schema_name"),
        "schema_version": manifest.get("schema_version"),
        "schema_sha256": manifest.get("schema_sha256"),
        "source_file": manifest.get("source_file"),
        "source_sha256": manifest.get("source_sha256"),
    }
    if len(parts) > 1:
        # Multi-part (appended) dataset: identity is the hash over the
        # ordered parts; every part is re-hashed by ``verify``.
        record["dataset_sha256"] = dataset_sha256(parts)
        record["parts"] = [{"file": p["file"], "sha256": p["sha256"],
                            "rows": p["rows"]} for p in parts]
    return record


def dataset_lineage_from_parquet(parquet_path: Path) -> dict[str, Any]:
    """Dataset link for a bare Parquet file (synthetic runs, no schema)."""
    import pyarrow.parquet as pq

    return {
        "kind": "parquet",
        "path": str(parquet_path),
        "parquet_file": Path(parquet_path).name,
        "parquet_sha256": sha256_file(parquet_path),
        "rows": pq.read_metadata(parquet_path).num_rows,
        "schema_sha256": None,
        "source_file": None,
        "source_sha256": None,
    }


def lineage_summary(report: object) -> dict[str, object] | None:
    """Short summary for registry/API; None for runs without lineage."""
    if not isinstance(report, dict):
        return None
    lineage = report.get("lineage")
    if not isinstance(lineage, dict):
        return None
    dataset = lineage.get("dataset")
    dataset = dataset if isinstance(dataset, dict) else {}
    return {
        "dataset_sha256": dataset.get("dataset_sha256")
        or dataset.get("parquet_sha256"),
        "schema_sha256": dataset.get("schema_sha256"),
        "split_sha256": lineage.get("split_sha256"),
    }


def read_run_lineage_summary(run_dir: Path) -> dict[str, object] | None:
    """Best-effort summary from ``run_dir/report.json`` (None if unavailable)."""
    try:
        report = json.loads((Path(run_dir) / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return lineage_summary(report)


# Verification ---------------------------------------------------------------


def _link(status: str, detail: str) -> dict[str, str]:
    return {"status": status, "detail": detail}


def _locate_dataset(dataset: dict[str, Any], data_root: Path | None) -> Path:
    stored = Path(str(dataset.get("path", "")))
    if data_root is None:
        return stored
    if dataset.get("kind") == "ingested":
        from core_engine.data_pipeline.ingest import MANIFEST_FILE

        if (data_root / MANIFEST_FILE).is_file():
            return data_root
        return data_root / str(dataset.get("directory_name") or stored.name)
    if (data_root / str(stored)).is_file() and not stored.is_absolute():
        return data_root / stored
    if data_root.is_file():
        return data_root
    return data_root / str(dataset.get("parquet_file"))


def _bad_part(location: Path, dataset: dict[str, Any]) -> str | None:
    """First problem among the recorded parts of a multi-part dataset."""
    parts = dataset.get("parts")
    if not isinstance(parts, list):
        return None
    for part in parts:
        path = location / str(part.get("file"))
        if not path.is_file():
            return f"{path.name} missing"
        if sha256_file(path) != part.get("sha256"):
            return f"part sha256 mismatch: {path.name}"
    return None


def _recompute_split(
    report: dict[str, Any], dataset: dict[str, Any], location: Path
) -> dict[str, dict[str, object]]:
    from core_engine.data_pipeline.splitting import RecordSplitter, SplitConfig

    split_config = SplitConfig(**report["split_config"])
    batch_size = int(report.get("training_config", {}).get("batch_size", 1024))
    # Record split (no group column): read the data once, assign each id.
    assign = RecordSplitter(split_config).assign
    if dataset.get("kind") == "ingested":
        from core_engine.data_pipeline.ingested_dataset import IngestedParquetDataset

        group = report.get("split_group_column")
        if group is None:
            return compute_split_counts_single_pass(
                IngestedParquetDataset(location, batch_size=batch_size),
                assign,
            )
        return compute_split_counts(
            lambda s: IngestedParquetDataset(
                location, batch_size=batch_size, split=s,  # type: ignore[arg-type]
                split_config=split_config, group_column=group,
            )
        )
    from core_engine.data_pipeline.dataset import SyntheticParquetDataset

    return compute_split_counts_single_pass(
        SyntheticParquetDataset(location, batch_size=batch_size), assign
    )


def _recompute_split_per_split(
    report: dict[str, Any], dataset: dict[str, Any], location: Path
) -> dict[str, dict[str, object]]:
    """Reference implementation: one full read per split (used by tests)."""
    from core_engine.data_pipeline.splitting import SplitConfig

    split_config = SplitConfig(**report["split_config"])
    batch_size = int(report.get("training_config", {}).get("batch_size", 1024))
    if dataset.get("kind") == "ingested":
        from core_engine.data_pipeline.ingested_dataset import IngestedParquetDataset

        return compute_split_counts(
            lambda s: IngestedParquetDataset(
                location, batch_size=batch_size, split=s,  # type: ignore[arg-type]
                split_config=split_config,
                group_column=report.get("split_group_column"),
            )
        )
    from core_engine.data_pipeline.dataset import SyntheticParquetDataset

    return compute_split_counts(
        lambda s: SyntheticParquetDataset(
            location, batch_size=batch_size, split=s,  # type: ignore[arg-type]
            split_config=split_config,
        )
    )


def verify_lineage(
    run_dir: str | Path, data_root: str | Path | None = None
) -> dict[str, Any]:
    """Recompute every available link. Never raises for missing data."""
    run = Path(run_dir).resolve()
    root = None if data_root is None else Path(data_root).resolve()
    links: dict[str, dict[str, str]] = {}
    result: dict[str, Any] = {"run_dir": str(run), "links": links}

    manifest_path = run / "integrity_manifest.json"
    if not manifest_path.is_file():
        links["model_artifact"] = _link("unverifiable", "integrity_manifest.json missing")
    else:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            verify_manifest(run, manifest, expected_files=RUN_FILES)
            sha = sha256_file(manifest_path)
            result["model_sha256"] = sha
            links["model_artifact"] = _link("ok", f"manifest sha256 {sha}")
        except (IntegrityError, OSError, ValueError) as error:
            links["model_artifact"] = _link("broken", str(error))

    try:
        report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        links["training_config"] = _link("broken", f"report.json unreadable: {error}")
        return _finish(result)
    lineage = report.get("lineage") if isinstance(report, dict) else None
    if not isinstance(lineage, dict):
        result["has_lineage"] = False
        for name in LINKS[1:]:
            links[name] = _link("unverifiable", "run has no lineage record")
        return _finish(result)
    result["has_lineage"] = True

    links["training_config"] = (
        _link("ok", "config hash matches")
        if config_sha256(report) == lineage.get("training_config_sha256")
        else _link("broken", "training/split config hash mismatch")
    )
    pre = run / "preprocessing.json"
    if not pre.is_file():
        links["preprocessing"] = _link("broken", "preprocessing.json missing")
    else:
        links["preprocessing"] = (
            _link("ok", "preprocessing.json hash matches")
            if sha256_file(pre) == lineage.get("preprocessing_sha256")
            else _link("broken", "preprocessing.json hash mismatch")
        )

    split = lineage.get("split") if isinstance(lineage.get("split"), dict) else {}
    split_self_ok = split_record_sha256(split) == lineage.get("split_sha256")
    dataset = lineage.get("dataset")
    if not isinstance(dataset, dict):
        links["dataset"] = _link("broken", "lineage has no dataset record")
        return _finish(result)

    location = _locate_dataset(dataset, root)
    result["dataset_location"] = str(location)
    unverifiable = "dataset files not found at " + str(location)
    data_ok = False
    if dataset.get("kind") == "ingested":
        from core_engine.data_pipeline.ingest import MANIFEST_FILE, SCHEMA_FILE
        from core_engine.data_pipeline.schema import DatasetSchema, SchemaError

        if not (location / MANIFEST_FILE).is_file():
            links["dataset"] = _link("unverifiable", unverifiable)
            links["schema"] = _link("unverifiable", unverifiable)
        else:
            parquet = location / str(dataset.get("parquet_file"))
            ds_manifest_ok = sha256_file(location / MANIFEST_FILE) == dataset.get(
                "manifest_sha256"
            )
            if not parquet.is_file():
                links["dataset"] = _link("broken", f"{parquet.name} missing")
            elif sha256_file(parquet) != dataset.get("parquet_sha256"):
                links["dataset"] = _link("broken", "parquet sha256 mismatch")
            elif bad_part := _bad_part(location, dataset):
                links["dataset"] = _link("broken", bad_part)
            elif not ds_manifest_ok:
                links["dataset"] = _link("broken", "dataset_manifest.json changed")
            else:
                links["dataset"] = _link("ok", "parquet + dataset manifest match")
                data_ok = True
            try:
                schema = DatasetSchema.load(location / SCHEMA_FILE)
                schema_sha = schema.schema_sha256
            except (OSError, ValueError, SchemaError) as error:
                schema_sha = None
                links["schema"] = _link("broken", f"schema unreadable: {error}")
            if schema_sha is not None:
                expected = {dataset.get("schema_sha256"), report.get(
                    "dataset_schema_sha256", dataset.get("schema_sha256"))}
                if expected == {schema_sha}:
                    links["schema"] = _link("ok", f"schema sha256 {schema_sha}")
                else:
                    links["schema"] = _link("broken", "schema sha256 mismatch")
                    data_ok = False
    else:
        links["schema"] = _link("ok", "no schema (bare parquet run)")
        if not location.is_file():
            links["dataset"] = _link("unverifiable", unverifiable)
        elif sha256_file(location) != dataset.get("parquet_sha256"):
            links["dataset"] = _link("broken", "parquet sha256 mismatch")
        else:
            links["dataset"] = _link("ok", "parquet sha256 matches")
            data_ok = True

    if not split_self_ok:
        links["split"] = _link("broken", "split record hash mismatch")
    elif not data_ok:
        links["split"] = _link(
            "unverifiable", "dataset not verified; split not recomputed"
        )
    else:
        try:
            recomputed = _recompute_split(report, dataset, location)
        except Exception as error:  # noqa: BLE001 - report, never crash
            links["split"] = _link("broken", f"split recompute failed: {error}")
        else:
            bad = [s for s in SPLITS if recomputed[s] != split.get("splits", {}).get(s)]
            links["split"] = (
                _link("broken", "split ids differ: " + ", ".join(bad))
                if bad
                else _link("ok", "split counts and id hashes reproduced")
            )
    return _finish(result)


def _finish(result: dict[str, Any]) -> dict[str, Any]:
    links = result["links"]
    broken = [n for n in LINKS if links.get(n, {}).get("status") == "broken"]
    unverifiable = [n for n in LINKS if links.get(n, {}).get("status") == "unverifiable"]
    result["first_broken"] = broken[0] if broken else None
    result["status"] = "broken" if broken else ("unverifiable" if unverifiable else "ok")
    return result


# CLI ------------------------------------------------------------------------


def _show_text(run: Path, report: dict[str, Any]) -> str:
    lineage = report.get("lineage")
    manifest = run / "integrity_manifest.json"
    model_sha = sha256_file(manifest) if manifest.is_file() else "(no manifest)"
    lines = [f"model artifact     {run.name}", f"  manifest sha256  {model_sha}"]
    if not isinstance(lineage, dict):
        lines.append("  (no lineage record: run predates lineage)")
        return "\n".join(lines)
    lines += [
        f"  <- training config sha256  {lineage.get('training_config_sha256')}",
        f"  <- preprocessing sha256    {lineage.get('preprocessing_sha256')}",
    ]
    split = lineage.get("split", {})
    lines.append(
        f"  <- split {split.get('algorithm')} seed={split.get('seed')} "
        f"group={split.get('group_column')} sha256={lineage.get('split_sha256')}"
    )
    for name, info in (split.get("splits") or {}).items():
        lines.append(f"       {name:10s} n={info.get('count')} ids={info.get('ids_sha256')}")
    dataset = lineage.get("dataset", {})
    lines += [
        f"  <- dataset ({dataset.get('kind')}) {dataset.get('path')}",
        f"       parquet {dataset.get('parquet_file')} {dataset.get('parquet_sha256')}",
        f"       schema  {dataset.get('schema_sha256')}",
        f"       source  {dataset.get('source_file')} {dataset.get('source_sha256')}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m core_engine.ml_engine.lineage")
    commands = parser.add_subparsers(dest="command", required=True)
    show = commands.add_parser("show", help="Print the lineage chain")
    show.add_argument("--run-dir", type=Path, required=True)
    show.add_argument("--json", action="store_true")
    verify = commands.add_parser("verify", help="Recompute every lineage link")
    verify.add_argument("--run-dir", type=Path, required=True)
    verify.add_argument("--data-root", type=Path, default=None)
    verify.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    run = args.run_dir.resolve()
    if args.command == "show":
        try:
            report = json.loads((run / "report.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            print(f"ERROR: cannot read report.json: {error}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(report.get("lineage"), indent=2, ensure_ascii=False))
        else:
            print(_show_text(run, report))
        return 0

    result = verify_lineage(run, args.data_root)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        for name in LINKS:
            link = result["links"].get(name)
            if link is not None:
                print(f"{name:16s} {link['status'].upper():13s} {link['detail']}")
        print(f"lineage: {result['status'].upper()}")
    if result["status"] == "broken":
        print(f"BROKEN LINK: {result['first_broken']}", file=sys.stderr)
        return 1
    return 2 if result["status"] == "unverifiable" else 0


if __name__ == "__main__":
    raise SystemExit(main())
