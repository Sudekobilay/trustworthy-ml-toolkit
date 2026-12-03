"""Draft a :class:`DatasetSchema` from a sample file (review before use).

python -m core_engine.data_pipeline.infer_schema SAMPLE --out schema.draft.json
    [--target NAME] [--name NAME] [--max-rows N] [--max-categories K]

The draft is a valid, loadable schema plus a notes file
(``<out>.notes.json``) listing every guess to review. Rules:

- dtype: ``bool`` (only ``true/false/yes/no`` text or Arrow bool), ``int``,
  ``float``, else ``string``; ``nullable`` if any sampled value is missing.
- roles: target from ``--target`` or a name like target/label/class/y
  (else the last column); integer ``id``/``*_id`` columns with unique values
  become ``id``; int/float become ``numerical`` with the observed
  ``min``/``max``; string/bool columns with at most ``--max-categories``
  distinct values become ``categorical`` (sorted categories); other string
  columns are left out (they would be recorded as extra columns).
- ``sensitive`` is never assigned automatically: columns whose names look
  sensitive are only listed in the notes.

Existing output files are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc

from core_engine.data_pipeline.ingest import _source_batches, source_format
from core_engine.data_pipeline.schema import ColumnSpec, DatasetSchema

TARGET_NAMES = ("target", "label", "class", "y", "outcome", "income")
SENSITIVE_HINTS = (
    "sex", "gender", "race", "ethnic", "religion", "age", "nationality",
    "native", "country", "marital", "disab", "pregnan", "orientation",
)
_TEXT_BOOL = {"true", "false", "yes", "no"}
_INT = re.compile(r"^[+-]?[0-9]+$")
_FLOAT = re.compile(r"^[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?$")


def _read_sample(path: Path, max_rows: int) -> pa.Table:
    _, batches = _source_batches(path, source_format(path), 1 << 20)
    parts, rows = [], 0
    for batch in batches:
        parts.append(batch)
        rows += batch.num_rows
        if rows >= max_rows:
            break
    if not parts:
        raise ValueError(f"Sample has no rows: {path}")
    return pa.Table.from_batches(parts).slice(0, max_rows)


def _values(column: pa.ChunkedArray) -> tuple[list, bool, str]:
    """(non-missing python values, any missing, inferred dtype)."""
    column = column.combine_chunks()
    if pa.types.is_dictionary(column.type):
        column = column.dictionary_decode()
    kind = column.type
    if pa.types.is_string(kind) or pa.types.is_large_string(kind):
        raw = column.to_pylist()
        values = [v for v in raw if v is not None and v.strip() != ""]
        missing = len(values) != len(raw)
        stripped = [v.strip() for v in values]
        if values and all(v.lower() in _TEXT_BOOL for v in stripped):
            return [v.lower() in ("true", "yes") for v in stripped], missing, "bool"
        if values and all(_INT.match(v) for v in stripped):
            return [int(v) for v in stripped], missing, "int"
        if values and all(_FLOAT.match(v) for v in stripped):
            return [float(v) for v in stripped], missing, "float"
        return values, missing, "string"
    missing = column.null_count > 0
    if pa.types.is_floating(kind):
        missing = missing or bool(pc.any(pc.is_nan(column)).as_py())
    values = [v for v in column.to_pylist() if v is not None and v == v]
    if pa.types.is_boolean(kind):
        return values, missing, "bool"
    if pa.types.is_integer(kind):
        return values, missing, "int"
    if pa.types.is_floating(kind):
        return values, missing, "float"
    return [str(v) for v in values], missing, "string"


def _number(value: float, dtype: str) -> float | int:
    return int(value) if dtype == "int" else float(value)


def infer_schema(
    path: str | Path,
    *,
    target: str | None = None,
    name: str | None = None,
    max_rows: int = 100_000,
    max_categories: int = 20,
) -> tuple[DatasetSchema, list[str]]:
    """Return ``(draft schema, notes)`` from up to ``max_rows`` sample rows."""
    path = Path(path)
    table = _read_sample(path, max_rows)
    notes = [
        f"Draft inferred from {table.num_rows} rows of {path.name}; review every "
        "column before use.",
        "No column was marked 'sensitive' automatically.",
    ]
    names = table.column_names
    if target is None:
        lowered = {n.lower(): n for n in names}
        target = next((lowered[t] for t in TARGET_NAMES if t in lowered), names[-1])
        notes.append(f"Target guessed as {target!r}; pass --target to choose.")
    elif target not in names:
        raise ValueError(f"Target column {target!r} not in sample.")

    columns: list[ColumnSpec] = []
    positive_label: object = 1
    for column_name in names:
        values, missing, dtype = _values(table.column(column_name))
        distinct = sorted(set(values), key=lambda v: (str(type(v)), v))
        lower = column_name.lower()
        if any(hint in lower for hint in SENSITIVE_HINTS):
            notes.append(
                f"{column_name!r} may be sensitive; consider role 'sensitive' "
                "(kept for fairness analysis, never a model input)."
            )
        if column_name == target:
            if missing:
                notes.append(f"Target {column_name!r} has missing values in the "
                             "sample; such rows will be invalid.")
            if dtype == "float":
                positive_label = 1.0
            elif distinct:
                positive_label = distinct[-1]
                if len(distinct) != 2:
                    notes.append(f"Target has {len(distinct)} distinct values; "
                                 "binary training needs a positive_label.")
            notes.append(f"positive_label set to {positive_label!r}; verify it.")
            columns.append(ColumnSpec(column_name, "target", dtype))
            continue
        if (
            dtype == "int" and not missing
            and (lower == "id" or lower.endswith("_id"))
            and len(distinct) == len(values)
        ):
            columns.append(ColumnSpec(column_name, "id", "int"))
            continue
        if dtype in ("int", "float"):
            low = _number(min(values), dtype) if values else None
            high = _number(max(values), dtype) if values else None
            columns.append(ColumnSpec(column_name, "numerical", dtype,
                                      nullable=missing, min=low, max=high))
            notes.append(f"{column_name!r}: min/max are the sample range "
                         f"[{low}, {high}]; widen if needed.")
            continue
        if distinct and len(distinct) <= max_categories:
            columns.append(ColumnSpec(column_name, "categorical", dtype,
                                      nullable=missing, categories=tuple(distinct)))
            continue
        notes.append(
            f"{column_name!r} left out: {dtype} with {len(distinct)} distinct "
            f"values (> {max_categories}); it will be ignored as an extra column."
        )

    schema_name = name or re.sub(r"[^A-Za-z0-9_-]", "_", path.stem) or "dataset"
    schema = DatasetSchema(
        name=schema_name, version=1, columns=tuple(columns),
        positive_label=positive_label, invalid_row_policy="reject",
    )
    return schema, notes


def notes_path(out: Path) -> Path:
    return out.with_name(out.name + ".notes.json")


def write_draft(schema: DatasetSchema, notes: list[str], out: Path) -> None:
    """Write ``out`` and its notes file; refuse to overwrite either."""
    targets = [out, notes_path(out)]
    for target in targets:
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite {target}")
    with out.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(schema.to_dict(), indent=2) + "\n")
    with notes_path(out).open("x", encoding="utf-8") as handle:
        handle.write(json.dumps({"notes": notes}, indent=2) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sample", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target")
    parser.add_argument("--name")
    parser.add_argument("--max-rows", type=int, default=100_000)
    parser.add_argument("--max-categories", type=int, default=20)
    args = parser.parse_args(argv)
    try:
        if args.out.exists() or notes_path(args.out).exists():
            raise FileExistsError(f"Refusing to overwrite {args.out}")
        schema, notes = infer_schema(
            args.sample, target=args.target, name=args.name,
            max_rows=args.max_rows, max_categories=args.max_categories,
        )
        write_draft(schema, notes, args.out)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Wrote draft schema {args.out} ({len(schema.columns)} columns)")
    for note in notes:
        print(f"- {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
