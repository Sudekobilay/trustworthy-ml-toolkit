"""Row-level data quality checks against a :class:`DatasetSchema`."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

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
    # Report-only profile of the written (valid) rows; never changes policy.
    duplicate_rows: int | None = None
    outliers: dict[str, int] = field(default_factory=dict)
    outlier_rule: str | None = None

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
            "duplicate_rows": self.duplicate_rows,
            "outliers": {n: c for n, c in self.outliers.items() if c},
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


# Vectorized checks --------------------------------------------------------
#
# ``_check_column`` above is the reference (row-by-row Python) definition of
# every check. ``_check_column_fast`` reproduces it with ``pyarrow.compute``
# for the common cases and hands every value it cannot reproduce exactly
# (non-ASCII text, ``nan``/``inf``/``1_000``/``+5`` spellings, very large
# integers, unusual Arrow types) to ``_check_column`` one value at a time.
# Counts, the invalid mask and the output values are therefore identical.

# Exactly the ASCII characters Python's str.strip() removes.
_PY_ASCII_SPACE = " \t\n\v\f\r\x1c\x1d\x1e\x1f"
_FLOAT_TEXT = r"^[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?$"
_INT_TEXT = r"^-?[0-9]{1,18}$"
_EXACT_INT = float(2**53)


def _np_mask(array: pa.Array) -> np.ndarray:
    """Boolean Arrow array -> numpy bool (nulls -> False)."""
    return np.asarray(
        pc.fill_null(array, False).to_numpy(zero_copy_only=False), dtype=bool
    )


def _strip(array: pa.Array) -> pa.Array:
    """``str.strip()`` for ASCII strings."""
    return pc.ascii_trim(array, characters=_PY_ASCII_SPACE)


def _normalize_input(column: pa.Array | pa.ChunkedArray) -> pa.Array | None:
    """Return a plain array of a supported type, or None (use slow path)."""
    if isinstance(column, pa.ChunkedArray):
        column = (
            column.combine_chunks() if column.num_chunks else pa.array([], column.type)
        )
    kind = column.type
    if pa.types.is_dictionary(kind):
        column = column.dictionary_decode()
        kind = column.type
    if pa.types.is_large_string(kind) or pa.types.is_string_view(kind):
        return column.cast(pa.string())
    if (
        pa.types.is_string(kind)
        or pa.types.is_null(kind)
        or pa.types.is_boolean(kind)
        or pa.types.is_integer(kind)
        or pa.types.is_floating(kind)
    ):
        return column
    return None


def _parse_fast(
    column: pa.Array, spec: ColumnSpec, todo: np.ndarray
) -> tuple[pa.Array, np.ndarray, np.ndarray]:
    """Parse rows in ``todo`` (non-missing); return (values, wrong_type, slow).

    ``values`` has the output type of the parsed value (float64, int64,
    bool or string) and is only meaningful where neither mask is set.
    """
    n = len(column)
    kind = column.type
    wrong = np.zeros(n, dtype=bool)
    slow = np.zeros(n, dtype=bool)
    dtype = spec.dtype
    target = {"float": pa.float64(), "int": pa.int64(), "bool": pa.bool_(),
              "string": pa.string()}[dtype]
    if pa.types.is_null(kind):
        return pa.nulls(n, target), wrong, slow
    if pa.types.is_string(kind):
        if dtype == "string":
            return column, wrong, slow
        text = _strip(column)
        if dtype == "bool":
            lowered = pc.ascii_lower(text)
            is_true = _np_mask(pc.is_in(lowered, value_set=pa.array(sorted(_TRUE))))
            is_false = _np_mask(
                pc.is_in(lowered, value_set=pa.array(sorted(_FALSE)))
            )
            wrong = todo & ~is_true & ~is_false
            return pa.array(is_true, type=pa.bool_()), wrong, slow
        pattern = _FLOAT_TEXT if dtype == "float" else _INT_TEXT
        ok = todo & _np_mask(pc.match_substring_regex(text, pattern))
        slow = todo & ~ok
        cleaned = pc.if_else(pa.array(ok), text, pa.scalar("0"))
        return pc.cast(cleaned, target), wrong, slow
    if pa.types.is_boolean(kind):
        if dtype == "bool":
            return column, wrong, slow
        # bool is never a valid float/int/string value
        return pa.nulls(n, target), todo.copy(), slow
    numeric = pa.types.is_integer(kind) or pa.types.is_floating(kind)
    assert numeric
    if dtype in ("bool", "string"):
        return pa.nulls(n, target), todo.copy(), slow
    if pa.types.is_integer(kind):
        if dtype == "float":
            if pa.types.is_unsigned_integer(kind) and kind.bit_width == 64:
                big = _np_mask(pc.greater(column, pa.scalar(2**63 - 1, kind)))
                slow = todo & big
                column = pc.if_else(pa.array(big), pa.scalar(0, kind), column)
            return column.cast(pa.float64(), safe=False), wrong, slow
        if pa.types.is_unsigned_integer(kind) and kind.bit_width == 64:
            big = _np_mask(pc.greater(column, pa.scalar(2**63 - 1, kind)))
            slow = todo & big
            column = pc.if_else(pa.array(big), pa.scalar(0, kind), column)
        return column.cast(pa.int64()), wrong, slow
    # floating input
    as_float = column.cast(pa.float64())
    if dtype == "float":
        return as_float, wrong, slow
    # int dtype: only integral finite floats are accepted (float.is_integer)
    values = np.asarray(as_float.to_numpy(zero_copy_only=False), dtype=np.float64)
    with np.errstate(invalid="ignore"):
        finite = np.isfinite(values)
        integral = finite & (np.floor(np.where(finite, values, 0.0)) == values)
        big = integral & (np.abs(np.where(finite, values, 0.0)) >= _EXACT_INT)
    wrong = todo & ~integral
    slow = todo & big
    safe = np.where(integral & ~big, values, 0.0).astype(np.int64)
    return pa.array(safe, type=pa.int64()), wrong, slow


def _check_column_fast(
    column: pa.Array | pa.ChunkedArray, spec: ColumnSpec, stats: ColumnQuality
) -> tuple[pa.Array, np.ndarray]:
    """Vectorized equivalent of :func:`_check_column`.

    Returns (output array of the output Arrow type with nulls at invalid or
    missing positions, invalid mask, mask of values that do not fit int64).
    """
    out_type = _arrow_type(spec)
    array = _normalize_input(column)
    if array is None:
        values = column.to_pylist()
        out, bad = _check_column(values, spec, stats)
        overflow = np.zeros(len(out), dtype=bool)
        if out_type == pa.int64():
            for j, value in enumerate(out):
                if isinstance(value, int) and not -(2**63) <= value < 2**63:
                    overflow[j] = True
                    out[j] = None
        return pa.array(out, type=out_type), bad, overflow

    n = len(array)
    kind = array.type
    is_null = np.asarray(array.is_null().to_numpy(zero_copy_only=False), dtype=bool)
    slow = np.zeros(n, dtype=bool)
    if pa.types.is_string(kind):
        # Non-ASCII text goes to the Python path (unicode strip/int/float).
        simple = _np_mask(pc.string_is_ascii(array))
        slow = ~is_null & ~simple
        blank = _np_mask(pc.equal(_strip(array), pa.scalar("")))
        missing = is_null | (blank & simple)
    else:
        missing = is_null
    missing &= ~slow
    todo = ~missing & ~slow

    values, wrong, parse_slow = _parse_fast(array, spec, todo)
    slow |= parse_slow
    wrong &= ~slow
    alive = todo & ~parse_slow & ~wrong

    nan_mask = np.zeros(n, dtype=bool)
    inf_mask = np.zeros(n, dtype=bool)
    if spec.dtype == "float":
        floats = np.asarray(values.to_numpy(zero_copy_only=False), dtype=np.float64)
        nan_mask = alive & np.isnan(floats)
        inf_mask = alive & np.isinf(floats)
        alive &= ~nan_mask & ~inf_mask
    elif spec.dtype == "int" and (spec.min is not None or spec.max is not None):
        ints = np.asarray(
            pc.fill_null(values, 0).to_numpy(zero_copy_only=False), dtype=np.int64
        )
        # int-vs-float comparison is exact in Python; keep it exact here
        slow |= alive & (np.abs(ints) >= int(_EXACT_INT))
        alive &= ~slow

    range_mask = np.zeros(n, dtype=bool)
    if spec.min is not None or spec.max is not None:
        numbers = np.asarray(
            pc.fill_null(values, 0).to_numpy(zero_copy_only=False), dtype=np.float64
        )
        if spec.min is not None:
            range_mask |= numbers < spec.min
        if spec.max is not None:
            range_mask |= numbers > spec.max
        range_mask &= alive
        alive &= ~range_mask

    unknown = np.zeros(n, dtype=bool)
    if spec.is_encoded:
        assert spec.categories is not None
        categories = pa.array(list(spec.categories), type=values.type)
        index = pc.index_in(values, value_set=categories)
        unknown = alive & np.asarray(
            index.is_null().to_numpy(zero_copy_only=False), dtype=bool
        )
        alive &= ~unknown
        values = index.cast(pa.int64())
    elif values.type != out_type:
        values = values.cast(out_type)

    if not spec.nullable:
        stats.missing += int(missing.sum())
    stats.wrong_type += int(wrong.sum())
    stats.nan += int(nan_mask.sum())
    stats.inf += int(inf_mask.sum())
    stats.out_of_range += int(range_mask.sum())
    stats.unknown_category += int(unknown.sum())
    bad = wrong | nan_mask | inf_mask | range_mask | unknown
    if not spec.nullable:
        bad |= missing

    result = pc.if_else(pa.array(alive), values, pa.nulls(n, out_type))
    overflow = np.zeros(n, dtype=bool)
    if slow.any():
        positions = np.flatnonzero(slow)
        python_values = array.take(pa.array(positions)).to_pylist()
        slow_out, slow_bad = _check_column(python_values, spec, stats)
        bad[positions] = slow_bad
        if out_type == pa.int64():
            # Values outside int64 only fail if the row is kept (as before).
            for j, value in enumerate(slow_out):
                if isinstance(value, int) and not -(2**63) <= value < 2**63:
                    overflow[positions[j]] = True
                    slow_out[j] = None
        result = pc.replace_with_mask(
            result, pa.array(slow), pa.array(slow_out, type=out_type)
        )
    return result, bad, overflow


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
    overflow = np.zeros(n, dtype=bool)
    arrays = []
    for spec in schema.columns:
        column = batch.column(batch.schema.get_field_index(spec.name))
        out, bad, too_big = _check_column_fast(
            column, spec, report.columns[spec.name]
        )
        invalid |= bad
        overflow |= too_big
        arrays.append(out)
    keep = ~invalid
    if (overflow & keep).any():
        raise OverflowError("Python int too large to convert to C long")
    report.rows_total += n
    report.rows_valid += int(keep.sum())
    out_schema = output_arrow_schema(schema)
    mask = pa.array(keep)
    columns = [_plain(a.filter(mask), f.type) for a, f in zip(arrays, out_schema)]
    return pa.Table.from_arrays(columns, schema=out_schema)


def _plain(array: pa.Array, kind: pa.DataType) -> pa.Array:
    return array if array.type == kind else array.cast(kind)


def process_batch_reference(
    batch: pa.Table | pa.RecordBatch,
    schema: DatasetSchema,
    report: QualityReport,
) -> pa.Table:
    """Row-by-row reference implementation (slow; used by equivalence tests)."""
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


# Report-only profile ---------------------------------------------------------

OUTLIER_RULE = (
    "IQR: x < Q1 - 1.5*IQR or x > Q3 + 1.5*IQR "
    "(linear-interpolation quantiles over non-null values)"
)
_MASK64 = np.uint64(0xFFFFFFFFFFFFFFFF)


def _mix64(x: np.ndarray) -> np.ndarray:
    """splitmix64 finalizer (uint64 -> uint64, wrapping)."""
    with np.errstate(over="ignore"):
        x = x ^ (x >> np.uint64(30))
        x = x * np.uint64(0xBF58476D1CE4E5B9)
        x = x ^ (x >> np.uint64(27))
        x = x * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def _column_codes(column: pa.Array) -> np.ndarray:
    """Deterministic 64-bit code per value (value bits; nulls distinct)."""
    import hashlib

    n = len(column)
    nulls = np.asarray(column.is_null().to_numpy(zero_copy_only=False), dtype=bool)
    kind = column.type
    if pa.types.is_string(kind):
        encoded = column.dictionary_encode()
        words = np.array(
            [
                int.from_bytes(
                    hashlib.blake2b(v.encode("utf-8"), digest_size=8).digest(), "little"
                )
                for v in encoded.dictionary.to_pylist()
            ],
            dtype=np.uint64,
        )
        indices = np.asarray(
            pc.fill_null(encoded.indices, 0).to_numpy(zero_copy_only=False)
        )
        codes = words[indices] if len(words) else np.zeros(n, dtype=np.uint64)
    elif pa.types.is_boolean(kind):
        codes = np.asarray(
            pc.fill_null(column, False).to_numpy(zero_copy_only=False), dtype=np.uint64
        )
    elif pa.types.is_floating(kind):
        values = np.asarray(
            pc.fill_null(column, 0.0).to_numpy(zero_copy_only=False), dtype=np.float64
        )
        codes = values.view(np.uint64)
    else:
        codes = np.asarray(
            pc.fill_null(column, 0).to_numpy(zero_copy_only=False), dtype=np.int64
        ).view(np.uint64)
    if nulls.any():
        codes = codes.copy()
        codes[nulls] = np.uint64(0x9E3779B97F4A7C15)
    return codes


def row_hashes(table: pa.Table | pa.RecordBatch) -> np.ndarray:
    """Vectorized 64-bit hash of every row (all columns, in order)."""
    h = np.full(table.num_rows, 0x243F6A8885A308D3, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for index in range(table.num_columns):
            column = table.column(index)
            if isinstance(column, pa.ChunkedArray):
                column = column.combine_chunks()
            h = _mix64((h * np.uint64(0x100000001B3)) ^ _column_codes(column)
                       ^ np.uint64(index + 1))
    return h


def profile_parquet(
    path: str | Path, schema: DatasetSchema
) -> tuple[int, dict[str, int]]:
    """Return (exact duplicate rows, IQR outlier count per numerical column).

    Duplicates: rows whose full 64-bit row hash equals an earlier row's
    (a hash collision could over-count; probability about n^2 / 2^65).
    Outliers: :data:`OUTLIER_RULE` over the non-null values of each
    ``numerical`` column. Report-only: the invalid-row policy ignores both.
    """
    import pyarrow.parquet as pq

    # Row group by row group without pre-buffering keeps peak memory low.
    with pq.ParquetFile(path, pre_buffer=False) as parquet_file:
        all_hashes = np.empty(parquet_file.metadata.num_rows, dtype=np.uint64)
        offset = 0
        for group in range(parquet_file.num_row_groups):
            batch = parquet_file.read_row_group(group, use_threads=False)
            all_hashes[offset:offset + batch.num_rows] = row_hashes(batch)
            offset += batch.num_rows
        all_hashes.sort()  # in place; sorted neighbours reveal duplicates
        duplicates = int(np.count_nonzero(all_hashes[1:] == all_hashes[:-1]))
        del all_hashes
        outliers: dict[str, int] = {}
        for spec in schema.numerical_features:
            column = parquet_file.read(columns=[spec.name], use_threads=False).column(0)
            values = column.drop_null()
            if not len(values):
                outliers[spec.name] = 0
                continue
            q1, q3 = pc.quantile(values, q=[0.25, 0.75],
                                 interpolation="linear").to_pylist()
            iqr = q3 - q1
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            outside = pc.or_(pc.less(values, low), pc.greater(values, high))
            outliers[spec.name] = int(pc.sum(outside).as_py() or 0)
    return duplicates, outliers


def add_profile(report: QualityReport, path: str | Path, schema: DatasetSchema) -> None:
    report.duplicate_rows, report.outliers = profile_parquet(path, schema)
    report.outlier_rule = OUTLIER_RULE
