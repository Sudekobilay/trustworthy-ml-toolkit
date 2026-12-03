"""P2: draft schema inference."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from core_engine.data_pipeline.infer_schema import infer_schema, main, notes_path
from core_engine.data_pipeline.ingest import ingest_files
from core_engine.data_pipeline.schema import DatasetSchema

CSV = (
    "id,age,income,sex,city,note,label\n"
    "1,30,10.5,Male,a,x1,yes\n"
    "2,41,,Female,b,x2,no\n"
    "3,25,7,Female,a,x3,yes\n"
    "4,52,3.25,Male,c,x4,no\n"
)


def test_infer_csv_draft_is_valid_and_ingests(tmp_path: Path) -> None:
    sample = tmp_path / "people.csv"
    sample.write_text(CSV, encoding="utf-8")
    schema, notes = infer_schema(sample, max_categories=3)
    by = {c.name: c for c in schema.columns}
    assert schema.name == "people" and schema.target.name == "label"
    assert by["id"].role == "id"
    assert (by["age"].role, by["age"].dtype, by["age"].min, by["age"].max) == (
        "numerical", "int", 25, 52)
    assert by["income"].dtype == "float" and by["income"].nullable
    assert by["sex"].role == "categorical"  # never sensitive automatically
    assert by["sex"].categories == ("Female", "Male")
    assert "note" not in by  # 4 distinct strings > limit 3
    assert schema.target.dtype == "bool" and schema.positive_label is True
    assert not schema.sensitive_columns
    assert any("'sex' may be sensitive" in n for n in notes)
    assert any("'note' left out" in n for n in notes)
    # the draft accepts its own sample
    assert ingest_files([sample], schema, tmp_path / "out")["rows"] == 4


def test_infer_parquet_and_target_option(tmp_path: Path) -> None:
    sample = tmp_path / "s.parquet"
    pq.write_table(pa.table({"x": [1.0, float("nan"), 3.0], "k": [0, 1, 1],
                             "flag": [True, False, None]}), sample)
    schema, _ = infer_schema(sample, target="k")
    by = {c.name: c for c in schema.columns}
    assert by["x"].nullable and by["x"].dtype == "float"
    assert schema.target.name == "k" and schema.positive_label == 1
    assert by["flag"].categories == (False, True) and by["flag"].nullable
    with pytest.raises(ValueError):
        infer_schema(sample, target="nope")


def test_cli_refuses_overwrite(tmp_path: Path, capsys) -> None:
    sample = tmp_path / "people.csv"
    sample.write_text(CSV, encoding="utf-8")
    out = tmp_path / "schema.draft.json"
    assert main([str(sample), "--out", str(out)]) == 0
    draft = DatasetSchema.load(out)
    assert draft.target.name == "label"
    assert "notes" in json.loads(notes_path(out).read_text(encoding="utf-8"))
    before = out.read_bytes()
    assert main([str(sample), "--out", str(out)]) == 1
    assert "Refusing to overwrite" in capsys.readouterr().err
    assert out.read_bytes() == before
