"""Phase 3a: schema contract, quality report, CSV ingestion, dataset manifest."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from core_engine.data_pipeline.ingest import (
    MANIFEST_FILE,
    QUALITY_FILE,
    SCHEMA_FILE,
    ingest_csv,
    verify_dataset,
)
from core_engine.data_pipeline.parquet_builder import (
    SYNTHETIC_SCHEMA,
    BuilderConfig,
    build_parquet,
    build_parquet_with_manifest,
)
from core_engine.data_pipeline.quality import DataQualityError, validate_table
from core_engine.data_pipeline.schema import (
    ColumnSpec,
    DatasetSchema,
    SchemaError,
    synthetic_schema,
)
from core_engine.security.integrity import IntegrityError, sha256_file

ROOT = Path(__file__).resolve().parents[1]


def make_schema(policy: str = "reject") -> DatasetSchema:
    return DatasetSchema(
        name="loans",
        version=2,
        columns=(
            ColumnSpec("id", "id", "int"),
            ColumnSpec("income", "numerical", "float", min=0.0, max=1000.0),
            ColumnSpec("color", "categorical", "string", categories=("red", "blue")),
            ColumnSpec("group", "sensitive", "string", categories=("a", "b", "c")),
            ColumnSpec("label", "target", "int"),
        ),
        positive_label=1,
        invalid_row_policy=policy,
    )


GOOD_CSV = "id,income,color,group,label\n1,10.5,blue,c,1\n2,20,red,a,0\n"
BAD_CSV = (
    "id,income,color,group,label,extra\n"
    "1,10.5,blue,c,1,x\n"
    "2,,red,a,0,x\n"  # missing
    "3,nan,red,a,0,x\n"  # nan
    "4,inf,red,a,0,x\n"  # inf
    "5,5000,red,a,0,x\n"  # out of range
    "6,1,green,a,0,x\n"  # unknown category
    "7,abc,red,a,0,x\n"  # wrong type
    "8,3,red,b,1,x\n"
)


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


# Schema ---------------------------------------------------------------------
def test_schema_json_round_trip_and_stable_sha() -> None:
    schema = make_schema()
    again = DatasetSchema.from_json(schema.to_json())
    assert again == schema
    assert again.schema_sha256 == schema.schema_sha256
    assert make_schema().schema_sha256 == schema.schema_sha256
    assert make_schema("drop").schema_sha256 != schema.schema_sha256


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d["columns"].append(dict(d["columns"][0])),  # duplicate name
        lambda d: d["columns"].pop(),  # no target
        lambda d: d["columns"].append(
            {"name": "t2", "role": "target", "dtype": "int"}
        ),
        lambda d: d["columns"][2].update(categories=[]),
        lambda d: d["columns"][2].update(categories=["red", "red"]),
        lambda d: d["columns"][1].update(min=5.0, max=1.0),
        lambda d: d["columns"][1].update(bogus=1),
        lambda d: d.update(bogus=1),
        lambda d: d.update(invalid_row_policy="ignore"),
        lambda d: d["columns"][1].update(role="feature"),
        lambda d: d["columns"][1].update(dtype="decimal"),
    ],
)
def test_schema_validation_errors(mutate) -> None:
    data = json.loads(make_schema().to_json())
    mutate(data)
    with pytest.raises(SchemaError):
        DatasetSchema.from_json(json.dumps(data))


def test_schema_accessors_and_encoding() -> None:
    schema = make_schema()
    assert [c.name for c in schema.numerical_features] == ["income"]
    assert [c.name for c in schema.categorical_features] == ["color"]
    assert [c.name for c in schema.sensitive_columns] == ["group"]
    assert schema.encode_category("color", "blue") == 1
    assert schema.encode_category("group", "c") == 2
    with pytest.raises(KeyError):
        schema.encode_category("color", "green")
    with pytest.raises(SchemaError):
        schema.encode_category("income", 1.0)


def test_synthetic_schema_matches_parquet_schema(tmp_path: Path) -> None:
    schema = synthetic_schema()
    assert schema.column_names == SYNTHETIC_SCHEMA.names
    path = build_parquet(BuilderConfig(tmp_path / "s.parquet", rows=50, batch_size=20))
    clean, report = validate_table(pq.read_table(path), schema)
    assert report.ok and report.rows_valid == 50
    assert clean["category_id"].to_pylist() == pq.read_table(path)[
        "category_id"
    ].to_pylist()


# Quality --------------------------------------------------------------------
def test_quality_counts_reject_and_drop(tmp_path: Path) -> None:
    csv_path = write(tmp_path / "bad.csv", BAD_CSV)
    with pytest.raises(DataQualityError) as info:
        ingest_csv(csv_path, make_schema("reject"), tmp_path / "out_reject")
    assert not (tmp_path / "out_reject").exists()
    report = info.value.report
    income = report.columns["income"]
    assert (income.missing, income.nan, income.inf) == (1, 1, 1)
    assert (income.out_of_range, income.wrong_type) == (1, 1)
    assert report.columns["color"].unknown_category == 1
    assert report.extra_columns == ["extra"]
    assert (report.rows_total, report.rows_valid) == (8, 2)
    json.dumps(report.to_dict())

    manifest = ingest_csv(csv_path, make_schema("drop"), tmp_path / "out_drop")
    assert manifest["rows"] == 2
    assert manifest["quality_summary"]["rows_dropped"] == 6
    table = pq.read_table(tmp_path / "out_drop" / "loans_v2.parquet")
    assert table["id"].to_pylist() == [1, 8]
    assert "extra" not in table.column_names


def test_missing_column_is_fatal(tmp_path: Path) -> None:
    csv_path = write(tmp_path / "m.csv", "id,income,color,label\n1,1,red,0\n")
    with pytest.raises(DataQualityError) as info:
        ingest_csv(csv_path, make_schema("drop"), tmp_path / "out")
    assert info.value.report.missing_columns == ["group"]


def test_validate_table_missing_and_wrong_type() -> None:
    table = pa.table(
        {
            "id": [1, 2],
            "income": [1.0, None],
            "color": ["red", "red"],
            "group": ["a", "z"],
            "label": [0, 1],
        }
    )
    clean, report = validate_table(table, make_schema("drop"))
    assert clean.num_rows == 1
    assert report.columns["income"].missing == 1
    assert report.columns["group"].unknown_category == 1


# Ingestion ------------------------------------------------------------------
def test_ingest_writes_files_and_encodes(tmp_path: Path) -> None:
    csv_path = write(tmp_path / "good.csv", GOOD_CSV)
    out = tmp_path / "out"
    manifest = ingest_csv(csv_path, make_schema(), out)
    names = {p.name for p in out.iterdir()}
    assert names == {"loans_v2.parquet", SCHEMA_FILE, QUALITY_FILE, MANIFEST_FILE}
    table = pq.read_table(out / "loans_v2.parquet")
    assert table["color"].to_pylist() == [1, 0]
    assert table["group"].to_pylist() == [2, 0]
    assert table.schema.field("color").type == pa.int64()
    assert manifest["source_file"] == "good.csv"
    assert manifest["source_sha256"] == sha256_file(csv_path)
    assert manifest["schema_sha256"] == make_schema().schema_sha256
    assert verify_dataset(out)["rows"] == 2


def test_tampered_parquet_fails_verification(tmp_path: Path) -> None:
    out = tmp_path / "out"
    ingest_csv(write(tmp_path / "g.csv", GOOD_CSV), make_schema(), out)
    path = out / "loans_v2.parquet"
    data = bytearray(path.read_bytes())
    data[10] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(IntegrityError):
        verify_dataset(out)


def test_tampered_schema_fails_verification(tmp_path: Path) -> None:
    out = tmp_path / "out"
    ingest_csv(write(tmp_path / "g.csv", GOOD_CSV), make_schema(), out)
    make_schema("drop").save(out / SCHEMA_FILE)
    with pytest.raises(IntegrityError):
        verify_dataset(out)


def test_non_empty_out_dir_refused(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        ingest_csv(write(tmp_path / "g.csv", GOOD_CSV), make_schema(), out)
    assert [p.name for p in out.iterdir()] == ["keep.txt"]


def test_empty_existing_out_dir_accepted(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    ingest_csv(write(tmp_path / "g.csv", GOOD_CSV), make_schema(), out)
    verify_dataset(out)


def test_multi_batch_reading(tmp_path: Path) -> None:
    lines = ["id,income,color,group,label"]
    lines += [f"{i},{i % 100}.5,{'red' if i % 2 else 'blue'},a,{i % 2}"
              for i in range(2000)]
    csv_path = write(tmp_path / "big.csv", "\n".join(lines) + "\n")
    out = tmp_path / "out"
    manifest = ingest_csv(
        csv_path, make_schema(), out, block_size=4096, row_group_size=500
    )
    assert manifest["rows"] == 2000
    assert manifest["row_groups"] > 1
    table = pq.read_table(out / "loans_v2.parquet")
    assert table["id"].to_pylist() == list(range(2000))


# Synthetic generator --------------------------------------------------------
def test_synthetic_manifest_keeps_parquet_bytes(tmp_path: Path) -> None:
    plain = build_parquet(BuilderConfig(tmp_path / "a" / "s.parquet", rows=30))
    with_manifest = build_parquet_with_manifest(
        BuilderConfig(tmp_path / "b" / "s.parquet", rows=30)
    )
    assert plain.read_bytes() == with_manifest.read_bytes()
    assert verify_dataset(with_manifest.parent)["schema_name"] == "synthetic"


def test_cli_ingest_and_verify(tmp_path: Path) -> None:
    csv_path = write(tmp_path / "g.csv", GOOD_CSV)
    schema_path = make_schema().save(tmp_path / "schema.json")
    out = tmp_path / "out"
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "ingest_dataset.py"),
         "--csv", str(csv_path), "--schema", str(schema_path), "--out", str(out)],
        capture_output=True, text=True, env=env, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "verify_dataset.py"), str(out)],
        capture_output=True, text=True, env=env, check=False,
    )
    assert result.returncode == 0 and "OK" in result.stdout
