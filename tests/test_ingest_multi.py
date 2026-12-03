"""P2: multi-file / multi-format ingest, append, manifest compatibility."""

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
    append_files,
    dataset_sha256,
    ingest_csv,
    ingest_files,
    verify_dataset,
)
from core_engine.data_pipeline.ingested_dataset import IngestedParquetDataset
from core_engine.data_pipeline.quality import OUTLIER_RULE, DataQualityError
from core_engine.data_pipeline.schema import ColumnSpec, DatasetSchema
from core_engine.security.integrity import IntegrityError, sha256_file
from tests.test_dataset_contract import GOOD_CSV, make_schema, write

ROOT = Path(__file__).resolve().parents[1]
MORE_CSV = "id,income,color,group,label\n3,30,red,b,1\n4,40,blue,a,0\n"


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def rows_of(directory: Path) -> list[dict]:
    manifest = verify_dataset(directory)
    out: list[dict] = []
    for part in manifest.get("parts") or [{"file": manifest["parquet_file"]}]:
        out += pq.read_table(directory / part["file"]).to_pylist()
    return out


def test_multi_format_ingest_sorted_and_recorded(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    write(src / "b.csv", MORE_CSV)
    write_jsonl(src / "a.jsonl", [
        {"id": 5, "income": 1.5, "color": "red", "group": "c", "label": 1},
        {"id": 6, "income": 2, "color": "blue", "group": "a", "label": 0},
    ])
    pq.write_table(
        pa.table({"id": [7], "income": [7.0], "color": ["red"], "group": ["b"],
                  "label": [1]}),
        src / "c.parquet",
    )
    inputs = [src / "c.parquet", src / "b.csv", src / "a.jsonl"]
    manifest = ingest_files(inputs, make_schema(), tmp_path / "out")
    assert [s["file"] for s in manifest["sources"]] == ["a.jsonl", "b.csv", "c.parquet"]
    assert [s["format"] for s in manifest["sources"]] == ["jsonl", "csv", "parquet"]
    assert [s["rows_valid"] for s in manifest["sources"]] == [2, 2, 1]
    assert manifest["sources"][1]["sha256"] == sha256_file(src / "b.csv")
    assert manifest["source_file"] is None and manifest["rows"] == 5
    assert manifest["dataset_sha256"] == manifest["parquet_sha256"]
    assert [r["id"] for r in rows_of(tmp_path / "out")] == [5, 6, 3, 4, 7]
    # input order does not matter
    again = ingest_files(list(reversed(inputs)), make_schema(), tmp_path / "out2")
    assert again["parquet_sha256"] == manifest["parquet_sha256"]


def test_single_csv_manifest_backward_compatible(tmp_path: Path) -> None:
    csv = write(tmp_path / "good.csv", GOOD_CSV)
    manifest = ingest_csv(csv, make_schema(), tmp_path / "out")
    assert manifest["source_file"] == "good.csv"
    assert manifest["source_sha256"] == sha256_file(csv)
    assert manifest["parts"] == [{"file": "loans_v2.parquet",
                                  "sha256": manifest["parquet_sha256"], "rows": 2}]


def _make_old_manifest(directory: Path) -> None:
    """Rewrite a manifest into the pre-P2 single-source format."""
    path = directory / MANIFEST_FILE
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for key in ("sources", "parts", "dataset_sha256", "append_history"):
        manifest.pop(key)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_old_manifest_still_verifies_and_appends(tmp_path: Path) -> None:
    out = tmp_path / "out"
    ingest_csv(write(tmp_path / "good.csv", GOOD_CSV), make_schema(), out)
    _make_old_manifest(out)
    assert verify_dataset(out)["rows"] == 2
    assert len(list(IngestedParquetDataset(out, batch_size=1))) == 2
    # the old source is recognized by SHA and skipped
    skipped = append_files(out, [tmp_path / "good.csv"])
    assert skipped["skipped_sources"] == ["good.csv"]
    manifest = append_files(out, [write(tmp_path / "more.csv", MORE_CSV)])
    assert manifest["rows"] == 4
    assert [s["file"] for s in manifest["sources"]] == ["good.csv", "more.csv"]


def test_duplicate_input_content_rejected(tmp_path: Path) -> None:
    a = write(tmp_path / "a.csv", GOOD_CSV)
    b = write(tmp_path / "b.csv", GOOD_CSV)
    with pytest.raises(ValueError, match="Duplicate input"):
        ingest_files([a, b], make_schema(), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_unsupported_and_missing_column(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        ingest_files([write(tmp_path / "a.txt", GOOD_CSV)], make_schema(),
                     tmp_path / "o1")
    bad = write_jsonl(tmp_path / "x.jsonl", [{"id": 1}])
    with pytest.raises(DataQualityError, match="Missing"):
        ingest_files([bad], make_schema(), tmp_path / "o2")
    assert not (tmp_path / "o2").exists()


def test_append_adds_only_new_files_and_never_touches_old(tmp_path: Path) -> None:
    out = tmp_path / "out"
    good = write(tmp_path / "good.csv", GOOD_CSV)
    first = ingest_files([good], make_schema(), out)
    old_bytes = {p.name: p.read_bytes() for p in out.iterdir() if p.name != MANIFEST_FILE}

    more = write(tmp_path / "more.csv", MORE_CSV)
    manifest = append_files(out, [good, more])
    assert manifest["rows"] == 4
    assert [p["file"] for p in manifest["parts"]] == [
        "loans_v2.parquet", "loans_v2.part-0001.parquet"]
    assert manifest["dataset_sha256"] == dataset_sha256(manifest["parts"])
    assert manifest["dataset_sha256"] != first["parquet_sha256"]
    history = manifest["append_history"]
    assert len(history) == 1 and history[0]["skipped_sources"] == ["good.csv"]
    assert history[0]["sources"] == [sha256_file(more)]
    for name, data in old_bytes.items():
        assert (out / name).read_bytes() == data
    assert verify_dataset(out)["rows"] == 4
    assert [r["id"] for r in rows_of(out)] == [1, 2, 3, 4]

    # re-appending the same files is a no-op
    before = (out / MANIFEST_FILE).read_bytes()
    again = append_files(out, [good, more])
    assert again["skipped_sources"] == ["good.csv", "more.csv"]
    assert (out / MANIFEST_FILE).read_bytes() == before

    # a second append makes part 2; the reader iterates all parts in order
    third = write_jsonl(tmp_path / "third.jsonl", [
        {"id": 9, "income": 9, "color": "red", "group": "a", "label": 1}])
    manifest = append_files(out, [third])
    assert len(manifest["parts"]) == 3 and manifest["rows"] == 5
    dataset = IngestedParquetDataset(out, batch_size=2)
    assert dataset.parquet_sha256 == manifest["dataset_sha256"]
    ids = [int(i) for b in dataset for i in b["record_id"].tolist()]
    assert ids == [1, 2, 3, 4, 9]
    assert dataset.column_values("color") == [1, 0, 0, 1, 0]


def test_append_failure_leaves_dataset_unchanged(tmp_path: Path) -> None:
    out = tmp_path / "out"
    ingest_files([write(tmp_path / "good.csv", GOOD_CSV)], make_schema(), out)
    snapshot = {p.name: p.read_bytes() for p in out.iterdir()}
    bad = write(tmp_path / "bad.csv", "id,income,color,group,label\n9,-5,red,a,1\n")
    with pytest.raises(DataQualityError):  # policy=reject
        append_files(out, [bad])
    assert {p.name: p.read_bytes() for p in out.iterdir()} == snapshot
    with pytest.raises(ValueError, match="Schema differs"):
        append_files(out, [bad], make_schema("drop"))


def test_append_refuses_tampered_dataset_and_detects_tampered_part(
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"
    ingest_files([write(tmp_path / "good.csv", GOOD_CSV)], make_schema(), out)
    append_files(out, [write(tmp_path / "more.csv", MORE_CSV)])
    part = out / "loans_v2.part-0001.parquet"
    part.write_bytes(part.read_bytes() + b"x")
    with pytest.raises(IntegrityError):
        verify_dataset(out)
    with pytest.raises(IntegrityError):
        append_files(out, [write(tmp_path / "c.csv", GOOD_CSV.replace("1,10.5", "8,1"))])


def test_leftover_part_is_not_reused(tmp_path: Path) -> None:
    out = tmp_path / "out"
    ingest_files([write(tmp_path / "good.csv", GOOD_CSV)], make_schema(), out)
    (out / "loans_v2.part-0001.parquet").write_bytes(b"orphan")
    manifest = append_files(out, [write(tmp_path / "more.csv", MORE_CSV)])
    assert manifest["parts"][1]["file"] == "loans_v2.part-0002.parquet"
    assert (out / "loans_v2.part-0001.parquet").read_bytes() == b"orphan"
    assert verify_dataset(out)["rows"] == 4


def test_manifest_part_list_tamper_detected(tmp_path: Path) -> None:
    out = tmp_path / "out"
    ingest_files([write(tmp_path / "good.csv", GOOD_CSV)], make_schema(), out)
    append_files(out, [write(tmp_path / "more.csv", MORE_CSV)])
    path = out / MANIFEST_FILE
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["parts"] = manifest["parts"][:1]  # hide the appended part
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(IntegrityError):
        verify_dataset(out)


def test_quality_profile_duplicates_and_outliers(tmp_path: Path) -> None:
    schema = DatasetSchema(
        name="p", version=1,
        columns=(ColumnSpec("x", "numerical", "float"),
                 ColumnSpec("c", "categorical", "string", categories=("a", "b")),
                 ColumnSpec("y", "target", "int")),
        positive_label=1,
    )
    lines = ["x,c,y"] + [f"{v},a,1" for v in range(1, 11)] + ["1,a,1", "1,b,1",
                                                             "1000,a,0", "-500,b,0"]
    manifest = ingest_files([write(tmp_path / "d.csv", "\n".join(lines) + "\n")],
                            schema, tmp_path / "out")
    report = json.loads((tmp_path / "out" / QUALITY_FILE).read_text(encoding="utf-8"))
    assert report["duplicate_rows"] == 1  # "1,a,1" twice; "1,b,1" differs
    assert report["outliers"] == {"x": 2}
    assert report["outlier_rule"] == OUTLIER_RULE
    assert report["rows_dropped"] == 0  # report-only
    assert manifest["quality_summary"]["duplicate_rows"] == 1


def test_cli_multi_and_append(tmp_path: Path) -> None:
    schema_path = tmp_path / "schema.json"
    make_schema().save(schema_path)
    good = write(tmp_path / "good.csv", GOOD_CSV)
    more = write(tmp_path / "more.csv", MORE_CSV)
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    script = str(ROOT / "examples" / "ingest_dataset.py")

    def run(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, script, *args], capture_output=True,
                              text=True, env=env, check=False)

    out = tmp_path / "out"
    assert run("--input", str(good), "--schema", str(schema_path),
               "--out", str(out)).returncode == 0
    result = run("--input", str(good), str(more), "--out", str(out), "--append")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Skipped already ingested: good.csv" in result.stdout
    result = run("--input", str(more), "--out", str(out), "--append")
    assert "Nothing new" in result.stdout
    assert verify_dataset(out)["rows"] == 4
    # files covered by the integrity manifest
    assert set(json.loads((out / MANIFEST_FILE).read_text())["files"]["files"]) == {
        "loans_v2.parquet", "loans_v2.part-0001.parquet", "schema.json",
        QUALITY_FILE, "quality_report.part-0001.json"}


def test_lineage_over_multi_part_dataset(tmp_path: Path) -> None:
    from core_engine.ml_engine.lineage import lineage_summary, verify_lineage
    from core_engine.ml_engine.schema_training import TrainingConfig, train_from_dataset
    from tests.test_schema_training_api import (
        ADULT_SCHEMA,
        _raw_adult_rows,
        download_adult,
    )

    csvs = []
    for seed in (3, 4):
        raw = tmp_path / f"raw{seed}" / "adult.data"
        raw.parent.mkdir()
        raw.write_text(_raw_adult_rows(150, seed=seed), encoding="utf-8")
        out = tmp_path / f"dl{seed}"
        assert download_adult.main(["--out", str(out), "--raw", str(raw),
                                    "--sha256", download_adult.sha256_file(raw)]) == 0
        csvs.append(out / "adult.csv")
    dataset = tmp_path / "ingested"
    schema = DatasetSchema.load(ADULT_SCHEMA)
    ingest_files([csvs[0]], schema, dataset)
    config = TrainingConfig(epochs=1, batch_size=64)
    old_run = train_from_dataset(dataset, tmp_path / "runs", config)

    manifest = append_files(dataset, [csvs[1]])
    assert len(manifest["parts"]) == 2
    # the dataset changed: an old run's lineage reports it, never silently OK
    old = verify_lineage(old_run)
    assert old["links"]["dataset"]["status"] == "broken"

    run = train_from_dataset(dataset, tmp_path / "runs", config)
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    record = report["lineage"]["dataset"]
    assert record["dataset_sha256"] == manifest["dataset_sha256"]
    assert [p["file"] for p in record["parts"]] == [p["file"] for p in manifest["parts"]]
    assert lineage_summary(report)["dataset_sha256"] == manifest["dataset_sha256"]
    splits = report["lineage"]["split"]["splits"]
    assert sum(s["count"] for s in splits.values()) == manifest["rows"]
    result = verify_lineage(run)
    assert result["status"] == "ok", result

    part = dataset / manifest["parts"][1]["file"]
    part.write_bytes(part.read_bytes()[:-1] + b"\x00")
    result = verify_lineage(run)
    assert result["links"]["dataset"]["status"] == "broken"
