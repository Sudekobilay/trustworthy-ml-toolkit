"""Vectorized quality checks must equal the row-by-row reference exactly."""

from __future__ import annotations

import random

import pyarrow as pa
import pytest

from core_engine.data_pipeline.quality import (
    new_report,
    process_batch,
    process_batch_reference,
)
from core_engine.data_pipeline.schema import ColumnSpec, DatasetSchema

STRING_POOL = [
    "", " ", "  \t", "0", "1", "-1", "+5", "007", "1.0", "1.5", "-0", "-0.0",
    ".5", "5.", "1e3", "1E-3", "1e400", "-1e400", "1e-400", "nan", "NaN", "inf",
    "-Infinity", "1_000", " 42 ", "\t7\n", "abc", "true", "False", "YES", "no",
    " yes ", "TRUE ", "2", "3", "9", "a", "b", "c", " a", "a ", "é",
    " 12 ", "\x1c3\x1c", "\x1f", "\x00", "\x7f1", "\u00a0true", "\x1ca", "٣", "99999999999999999999", "-99999999999999999999", "123456789012345678",
    "-9007199254740993", "9007199254740993", "1.7976931348623157e308", "0x10",
    "1e", "e5", "--1", "1.2.3", None,
]


def schema(policy: str = "drop") -> DatasetSchema:
    return DatasetSchema(
        name="eq",
        version=1,
        columns=(
            ColumnSpec("f", "numerical", "float", nullable=True, min=-10.0, max=1e6),
            ColumnSpec("f2", "numerical", "float"),
            ColumnSpec("i", "numerical", "int", min=0, max=100),
            ColumnSpec("i2", "numerical", "int", nullable=True),
            ColumnSpec("c", "categorical", "string", categories=("a", "b", " a")),
            ColumnSpec("ci", "categorical", "int", categories=(0, 1, 2, 3)),
            ColumnSpec("cb", "sensitive", "bool", nullable=True,
                       categories=(False, True)),
            ColumnSpec("b", "target", "bool"),
            ColumnSpec("s", "id", "string"),
        ),
        positive_label=True,
        invalid_row_policy=policy,
    )


def compare(batch: pa.Table | pa.RecordBatch, sch: DatasetSchema | None = None) -> None:
    sch = sch or schema()
    fast_report, ref_report = new_report(sch), new_report(sch)
    try:
        ref = process_batch_reference(batch, sch, ref_report)
    except (OverflowError, pa.ArrowException) as error:
        with pytest.raises(type(error)):
            process_batch(batch, sch, fast_report)
        return
    fast = process_batch(batch, sch, fast_report)
    assert fast_report.to_dict() == ref_report.to_dict()
    assert fast.schema.equals(ref.schema, check_metadata=True)
    assert fast.equals(ref)
    assert fast.to_pylist() == ref.to_pylist()


def string_batch(rng: random.Random, n: int) -> pa.Table:
    names = schema().column_names
    return pa.table(
        {k: pa.array([rng.choice(STRING_POOL) for _ in range(n)], pa.string())
         for k in names}
    )


@pytest.mark.parametrize("seed", range(8))
def test_random_string_batches(seed: int) -> None:
    compare(string_batch(random.Random(seed), 400))


def test_every_pool_value_in_every_column() -> None:
    names = schema().column_names
    compare(pa.table({k: pa.array(STRING_POOL, pa.string()) for k in names}))


def test_empty_batch() -> None:
    compare(string_batch(random.Random(0), 0))


def _typed_values(rng: random.Random, n: int) -> dict[str, pa.Array]:
    floats = [rng.choice([0.0, -0.0, 1.5, -11.0, 2e6, float("nan"), float("inf"),
                          -float("inf"), 3.0, 1e17, 2.0**53 + 2, None])
              for _ in range(n)]
    ints = [rng.choice([0, 1, 2, 3, 4, -1, 100, 101, 2**53 + 1, -(2**60), None])
            for _ in range(n)]
    bools = [rng.choice([True, False, None]) for _ in range(n)]
    return {
        "float64": pa.array(floats, pa.float64()),
        "float32": pa.array(floats, pa.float64()).cast(pa.float32(), safe=False),
        "int64": pa.array(ints, pa.int64()),
        "int8": pa.array([rng.choice([0, 1, 3, -5, 127, None]) for _ in range(n)],
                         pa.int8()),
        "uint64": pa.array([rng.choice([0, 3, 2**64 - 1, 2**63, None])
                            for _ in range(n)], pa.uint64()),
        "bool": pa.array(bools, pa.bool_()),
        "string": pa.array([rng.choice(STRING_POOL) for _ in range(n)]),
        "large_string": pa.array([rng.choice(STRING_POOL) for _ in range(n)],
                                 pa.large_string()),
        "dict": pa.array([rng.choice(["a", "b", "z", None]) for _ in range(n)]
                         ).dictionary_encode(),
        "null": pa.nulls(n),
        "date": pa.array([None] * n, pa.date32()),
    }


@pytest.mark.parametrize("seed", range(6))
def test_typed_inputs_in_every_column(seed: int) -> None:
    rng = random.Random(seed)
    n = 200
    names = schema().column_names
    for kind, array in _typed_values(rng, n).items():
        for target in names:
            columns = {k: pa.array(["1"] * n) for k in names}
            columns["c"] = pa.array(["a"] * n)
            columns["b"] = pa.array(["true"] * n)
            columns["cb"] = pa.array(["false"] * n)
            columns[target] = array
            try:
                compare(pa.table(columns))
            except AssertionError as error:  # pragma: no cover - diagnostic
                raise AssertionError(f"{kind} in {target}: {error}") from error


def test_record_batch_and_chunked_input() -> None:
    table = pa.concat_tables(
        [string_batch(random.Random(1), 50), string_batch(random.Random(2), 70)]
    )
    compare(table)
    for batch in table.to_batches():
        compare(batch)


def test_ingest_output_bytes_identical(tmp_path, monkeypatch) -> None:
    import csv

    from core_engine.data_pipeline import ingest as ingest_module
    from core_engine.data_pipeline.ingest import ingest_csv

    rng = random.Random(5)
    sch = schema("drop")
    pool = [v or "" for v in STRING_POOL if v is None or ("\n" not in v and "9999999" not in v)]
    path = tmp_path / "data.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(sch.column_names)
        for _ in range(3000):
            writer.writerow([rng.choice(pool) for _ in sch.column_names])
    fast = ingest_csv(path, sch, tmp_path / "fast", block_size=4096)
    monkeypatch.setattr(ingest_module, "process_batch", process_batch_reference)
    ref = ingest_csv(path, sch, tmp_path / "ref", block_size=4096)
    assert fast["parquet_sha256"] == ref["parquet_sha256"]
    assert fast["quality_summary"] == ref["quality_summary"]
    assert (tmp_path / "fast" / "quality_report.json").read_bytes() == (
        tmp_path / "ref" / "quality_report.json"
    ).read_bytes()
