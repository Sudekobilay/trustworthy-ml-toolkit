"""Row-level data quality checks against a :class:`DatasetSchema`."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field

import numpy as np
import pyarrow as pa

from core_engine.data_pipeline.schema import ColumnSpec, DatasetSchema

_ISSUES = ("missing", "nan", "inf", "out_of_range", "unknown_category", "wrong_type")
_TRUE = {"true", "1", "yes"}
_FALSE = {"false", "0", "no"}


@dataclass
class ColumnQuality:
    missing: int = 0
    nan: int = 0
    inf: int = 0
    out_of_range: int = 0
    unknown_category: int = 0
    wrong_type: int = 0

    @property
    def total(self) -> int:
        return sum(getattr(self, name) for name in _ISSUES)


@dataclass
class QualityReport:
    schema_name: str
    schema_version: int
    schema_sha256: str
    policy: str
    rows_total: int = 0
    rows_valid: int = 0
    rows_dropped: int = 0
    columns: dict[str, ColumnQuality] = field(default_factory=dict)
    missing_columns: list[str] = field(default_factory=list)
    extra_columns: list[str] = field(default_factory=list)

    @property
    def rows_invalid(self) -> int:
        return self.rows_total - self.rows_valid

    @property
    def ok(self) -> bool:
        return not self.missing_columns and self.rows_invalid == 0

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["rows_invalid"] = self.rows_invalid
        return data

    def summary(self) -> dict[str, object]:
        return {
            "rows_total": self.rows_total,
            "rows_valid": self.rows_valid,
            "rows_dropped": self.rows_dropped,
            "policy": self.policy,
            "issues": {n: c.total for n, c in self.columns.items() if c.total},
            "extra_columns": list(self.extra_columns),
        }


class DataQualityError(ValueError):
    """Data violated the contract; ``report`` holds the details."""

    def __init__(self, message: str, report: QualityReport) -> None:
        super().__init__(message)
        self.report = report


def new_report(schema: DatasetSchema) -> QualityReport:
    return QualityReport(
        schema_name=schema.name,
        schema_version=schema.version,
        schema_sha256=schema.schema_sha256,
        policy=schema.invalid_row_policy,
        columns={c.name: ColumnQuality() for c in schema.columns},
    )


def _parse_scalar(value: object, dtype: str) -> object:
    """Return a typed value or raise ValueError/TypeError on wrong type."""
    if dtype == "float":
        if isinstance(value, bool):
            raise TypeError
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            return float(value.strip())
        raise TypeError
    if dtype == "int":
        if isinstance(value, bool):
            raise TypeError
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            if value.is_integer():
                return int(value)
            raise ValueError
        if isinstance(value, str):
            return int(value.strip())
        raise TypeError
    if dtype == "bool":
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            text = value.strip().lower()
            if text in _TRUE:
                return True
            if text in _FALSE:
                return False
        raise ValueError
    if isinstance(value, str):
        return value
    raise TypeError


def _check_column(
    values: list[object], spec: ColumnSpec, stats: ColumnQuality
) -> tuple[list[object], np.ndarray]:
    """Return (output values, invalid mask) for one column."""
    out: list[object] = []
    bad = np.zeros(len(values), dtype=bool)
    lookup = None
    if spec.is_encoded:
        assert spec.categories is not None
        lookup = {c: i for i, c in enumerate(spec.categories)}

    for i, raw in enumerate(values):
        if raw is None or (isinstance(raw, str) and raw.strip() == ""):
            if not spec.nullable:
                stats.missing += 1
                bad[i] = True
            out.append(None)
            continue
        try:
            value = _parse_scalar(raw, spec.dtype)
        except (TypeError, ValueError):
            stats.wrong_type += 1
            bad[i] = True
            out.append(None)
            continue
        if isinstance(value, float):
            if math.isnan(value):
                stats.nan += 1
                bad[i] = True
                out.append(None)
                continue
            if math.isinf(value):
                stats.inf += 1
                bad[i] = True
                out.append(None)
                continue
        if (spec.min is not None and value < spec.min) or (
            spec.max is not None and value > spec.max
        ):
            stats.out_of_range += 1
            bad[i] = True
            out.append(None)
            continue
        if lookup is not None:
            # type check avoids True == 1 confusions
            index = lookup.get(value)
            if index is None or type(spec.categories[index]) is not type(value):
                stats.unknown_category += 1
                bad[i] = True
                out.append(None)
                continue
            value = index
        out.append(value)
    return out, bad


def _arrow_type(spec: ColumnSpec) -> pa.DataType:
    if spec.is_encoded or spec.dtype == "int":
        return pa.int64()
    return {"float": pa.float64(), "string": pa.string(), "bool": pa.bool_()}[
        spec.dtype
    ]


def output_arrow_schema(schema: DatasetSchema) -> pa.Schema:
    """Arrow schema of validated/encoded output (categoricals as int64)."""
    return pa.schema(
        [pa.field(c.name, _arrow_type(c), nullable=c.nullable) for c in schema.columns],
        metadata={
            b"dataset_schema_name": schema.name.encode(),
            b"dataset_schema_version": str(schema.version).encode(),
            b"dataset_schema_sha256": schema.schema_sha256.encode(),
        },
    )


def check_columns(
    names: Iterable[str], schema: DatasetSchema, report: QualityReport
) -> None:
    """Record missing/extra columns; missing columns are always fatal."""
    present = list(names)
    report.missing_columns = [n for n in schema.column_names if n not in present]
    report.extra_columns = [n for n in present if n not in schema.column_names]
    if report.missing_columns:
        raise DataQualityError(
            f"Missing required columns: {report.missing_columns}", report
        )


def process_batch(
    batch: pa.Table | pa.RecordBatch,
    schema: DatasetSchema,
    report: QualityReport,
) -> pa.Table:
    """Validate/encode one batch, update ``report``, return valid rows.

    Invalid rows are always removed from the returned table; the caller
    decides (via :func:`finalize`) whether that is acceptable.
    """
    n = batch.num_rows
    invalid = np.zeros(n, dtype=bool)
    arrays = []
    for spec in schema.columns:
        values = batch.column(batch.schema.get_field_index(spec.name)).to_pylist()
        out, bad = _check_column(values, spec, report.columns[spec.name])
        invalid |= bad
        arrays.append(out)
    keep = ~invalid
    report.rows_total += n
    report.rows_valid += int(keep.sum())
    out_schema = output_arrow_schema(schema)
    columns = [
        pa.array([v for v, k in zip(vals, keep) if k], type=f.type)
        for vals, f in zip(arrays, out_schema)
    ]
    return pa.Table.from_arrays(columns, schema=out_schema)


def finalize(report: QualityReport) -> None:
    """Apply the invalid-row policy after all batches were processed."""
    if report.rows_invalid == 0:
        return
    if report.policy == "reject":
        raise DataQualityError(
            f"{report.rows_invalid} invalid rows (policy=reject).", report
        )
    report.rows_dropped = report.rows_invalid


def validate_table(
    data: pa.Table | Iterable[pa.RecordBatch], schema: DatasetSchema
) -> tuple[pa.Table, QualityReport]:
    """Validate a table (or batches); return (clean encoded table, report)."""
    report = new_report(schema)
    batches = data.to_batches() if isinstance(data, pa.Table) else list(data)
    names = data.column_names if isinstance(data, pa.Table) else (
        batches[0].schema.names if batches else []
    )
    check_columns(names, schema, report)
    parts = [process_batch(b, schema, report) for b in batches]
    finalize(report)
    if not parts:
        return output_arrow_schema(schema).empty_table(), report
    return pa.concat_tables(parts), report
