"""P3: dataset versioning and data lineage (tmp dirs only)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core_engine.data_pipeline.ingest import ingest_csv
from core_engine.data_pipeline.schema import DatasetSchema
from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.lineage import ids_sha256, verify_lineage
from core_engine.ml_engine.registry import ModelRegistry
from core_engine.ml_engine.schema_training import TrainingConfig, train_from_dataset
from core_engine.security.integrity import build_manifest
from fastapi_boilerplate.app.main import create_app
from tests.test_schema_training_api import ADULT_SCHEMA, _raw_adult_rows, download_adult

ROOT = Path(__file__).resolve().parents[1]
RUN_FILES = ["model_state.pt", "preprocessing.json", "report.json"]
CONFIG = TrainingConfig(epochs=1, batch_size=64)


@pytest.fixture(scope="module")
def lineage_env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("lineage")
    raw = root / "raw" / "adult.data"
    raw.parent.mkdir()
    raw.write_text(_raw_adult_rows(200, seed=3), encoding="utf-8")
    out = root / "download"
    assert download_adult.main(
        ["--out", str(out), "--raw", str(raw),
         "--sha256", download_adult.sha256_file(raw)]
    ) == 0
    dataset = root / "ingested"
    ingest_csv(out / "adult.csv", DatasetSchema.load(ADULT_SCHEMA), dataset)
    run = train_from_dataset(dataset, root / "runs", CONFIG)
    return {"root": root, "dataset": dataset, "run": run}


def _copy(env: dict[str, Path], tmp_path: Path) -> tuple[Path, Path]:
    run = tmp_path / "run"
    data = tmp_path / "ingested"
    shutil.copytree(env["run"], run)
    shutil.copytree(env["dataset"], data)
    return run, data


def _rewrite_report(run: Path, change) -> None:
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    change(report)
    (run / "report.json").write_text(json.dumps(report), encoding="utf-8")
    (run / "integrity_manifest.json").write_text(
        json.dumps(build_manifest(run, RUN_FILES)), encoding="utf-8"
    )


def test_ids_hash_is_order_independent() -> None:
    assert ids_sha256([3, 1, 2]) == ids_sha256([2, 3, 1])
    assert ids_sha256([1, 2])[1] != ids_sha256([1, 3])[1]


def test_end_to_end_verify_ok(lineage_env: dict[str, Path]) -> None:
    report = load_verified_artifacts(lineage_env["run"]).report
    lineage = report["lineage"]
    splits = lineage["split"]["splits"]
    assert sum(s["count"] for s in splits.values()) == lineage["dataset"]["rows"]
    assert lineage["dataset"]["schema_sha256"] == report["dataset_schema_sha256"]
    assert lineage["dataset"]["source_sha256"]
    result = verify_lineage(lineage_env["run"])
    assert result["status"] == "ok", result
    assert all(link["status"] == "ok" for link in result["links"].values())


def test_tampered_dataset_breaks_dataset_link(
    lineage_env: dict[str, Path], tmp_path: Path
) -> None:
    run, data = _copy(lineage_env, tmp_path)
    parquet = next(data.glob("*.parquet"))
    parquet.write_bytes(parquet.read_bytes() + b"x")
    result = verify_lineage(run, data)
    assert result["first_broken"] == "dataset"


def test_tampered_schema_breaks_schema_link(
    lineage_env: dict[str, Path], tmp_path: Path
) -> None:
    run, data = _copy(lineage_env, tmp_path)
    path = data / "schema.json"
    schema = json.loads(path.read_text(encoding="utf-8"))
    schema["version"] = int(schema["version"]) + 1
    path.write_text(json.dumps(schema), encoding="utf-8")
    result = verify_lineage(run, data)
    assert result["links"]["schema"]["status"] == "broken"
    assert result["status"] == "broken"


def test_tampered_split_record_breaks_split_link(
    lineage_env: dict[str, Path], tmp_path: Path
) -> None:
    run, data = _copy(lineage_env, tmp_path)

    def change(report: dict) -> None:
        report["lineage"]["split"]["splits"]["train"]["count"] += 1

    _rewrite_report(run, change)
    assert verify_lineage(run, data)["first_broken"] == "split"


def test_split_with_rehashed_record_is_recomputed(
    lineage_env: dict[str, Path], tmp_path: Path
) -> None:
    from core_engine.ml_engine.lineage import split_record_sha256

    run, data = _copy(lineage_env, tmp_path)

    def change(report: dict) -> None:
        lineage = report["lineage"]
        lineage["split"]["splits"]["test"]["ids_sha256"] = "0" * 64
        lineage["split_sha256"] = split_record_sha256(lineage["split"])

    _rewrite_report(run, change)
    result = verify_lineage(run, data)
    assert result["first_broken"] == "split"
    assert "test" in result["links"]["split"]["detail"]


def test_tampered_config_breaks_config_link(
    lineage_env: dict[str, Path], tmp_path: Path
) -> None:
    run, data = _copy(lineage_env, tmp_path)
    _rewrite_report(run, lambda r: r["training_config"].update(learning_rate=0.5))
    assert verify_lineage(run, data)["first_broken"] == "training_config"


def test_tampered_report_without_new_manifest_breaks_model_link(
    lineage_env: dict[str, Path], tmp_path: Path
) -> None:
    run, data = _copy(lineage_env, tmp_path)
    path = run / "report.json"
    path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    assert verify_lineage(run, data)["first_broken"] == "model_artifact"


def test_missing_dataset_is_unverifiable(
    lineage_env: dict[str, Path], tmp_path: Path
) -> None:
    run, _ = _copy(lineage_env, tmp_path)
    result = verify_lineage(run, tmp_path / "nowhere")
    assert result["status"] == "unverifiable"
    assert result["links"]["dataset"]["status"] == "unverifiable"
    assert result["links"]["split"]["status"] == "unverifiable"
    assert result["links"]["model_artifact"]["status"] == "ok"


def test_retrain_reproduces_split_hash(
    lineage_env: dict[str, Path], tmp_path: Path
) -> None:
    again = train_from_dataset(lineage_env["dataset"], tmp_path / "runs", CONFIG)
    first = load_verified_artifacts(lineage_env["run"]).report["lineage"]
    second = load_verified_artifacts(again).report["lineage"]
    assert first["split_sha256"] == second["split_sha256"]
    assert first["training_config_sha256"] == second["training_config_sha256"]
    other = train_from_dataset(
        lineage_env["dataset"], tmp_path / "runs", TrainingConfig(
            seed=7, epochs=1, batch_size=64)
    )
    third = load_verified_artifacts(other).report["lineage"]
    assert third["split_sha256"] != first["split_sha256"]


def _with_manifest(run: Path) -> Path:
    (run / "integrity_manifest.json").write_text(
        json.dumps(build_manifest(run, RUN_FILES)), encoding="utf-8"
    )
    return run


def test_old_run_without_lineage(saved_run: Path, tmp_path: Path) -> None:
    _with_manifest(saved_run)
    result = verify_lineage(saved_run)
    assert result["has_lineage"] is False
    assert result["links"]["model_artifact"]["status"] == "ok"
    assert result["status"] == "unverifiable"
    registry = ModelRegistry(tmp_path / "reg" / "events.jsonl")
    sha = registry.register(saved_run)
    assert registry.models()[sha] == {"run_id": saved_run.name, "status": "registered"}
    event = json.loads(registry.path.read_text(encoding="utf-8"))
    assert "lineage" not in event


def test_old_model_info_unchanged(
    saved_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ML_RUN_DIR", str(_with_manifest(saved_run)))
    with TestClient(create_app()) as client:
        info = client.get("/model/info").json()
    assert "lineage" not in info
    assert set(info) == {
        "artifact_id", "model_type", "numerical_features",
        "categorical_cardinalities", "parameter_count", "output", "calibrated",
        "capabilities",
    }


def test_registry_and_model_info_expose_lineage(
    lineage_env: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lineage = load_verified_artifacts(lineage_env["run"]).report["lineage"]
    expected = {
        "dataset_sha256": lineage["dataset"]["parquet_sha256"],
        "schema_sha256": lineage["dataset"]["schema_sha256"],
        "split_sha256": lineage["split_sha256"],
    }
    registry = ModelRegistry(tmp_path / "reg" / "events.jsonl")
    sha = registry.register(lineage_env["run"])
    assert registry.models()[sha]["lineage"] == expected
    registry.promote(sha)
    monkeypatch.setenv("ML_RUN_DIR", str(lineage_env["run"]))
    monkeypatch.setenv("ML_REGISTRY_PATH", str(registry.path))
    monkeypatch.setenv("ML_TRACE_READ_KEY", "test-only-read-key")
    with TestClient(create_app()) as client:
        assert client.get("/model/info").json()["lineage"] == expected
        body = client.get(
            "/registry", headers={"X-Trace-Read-Key": "test-only-read-key"}
        )
    assert body.status_code == 200, body.text
    assert body.json()["models"][0]["lineage"] == expected


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "core_engine.ml_engine.lineage", *args],
        capture_output=True, text=True, cwd=ROOT,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"}, check=False,
    )


def test_cli_show_and_verify(lineage_env: dict[str, Path], tmp_path: Path) -> None:
    run = str(lineage_env["run"])
    shown = _cli("show", "--run-dir", run)
    assert shown.returncode == 0, shown.stderr
    assert "split" in shown.stdout and "dataset" in shown.stdout
    as_json = json.loads(_cli("show", "--run-dir", run, "--json").stdout)
    assert as_json["format_version"] == 1
    ok = _cli("verify", "--run-dir", run)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "lineage: OK" in ok.stdout
    missing = _cli("verify", "--run-dir", run, "--data-root", str(tmp_path / "none"))
    assert missing.returncode == 2
    assert "UNVERIFIABLE" in missing.stdout

    bad_run, data = _copy(lineage_env, tmp_path)
    parquet = next(data.glob("*.parquet"))
    parquet.write_bytes(parquet.read_bytes()[:-1] + b"\0")
    broken = _cli("verify", "--run-dir", str(bad_run), "--data-root", str(data))
    assert broken.returncode == 1
    assert "BROKEN LINK: dataset" in broken.stderr


def test_synthetic_parquet_lineage(saved_run: Path, tmp_path: Path) -> None:
    """Same record shape that examples/train_tabular.py writes."""
    from core_engine.data_pipeline.dataset import SyntheticParquetDataset
    from core_engine.data_pipeline.parquet_builder import BuilderConfig, build_parquet
    from core_engine.data_pipeline.splitting import SplitConfig
    from core_engine.ml_engine.lineage import (
        build_lineage,
        compute_split_counts,
        dataset_lineage_from_parquet,
    )

    source = tmp_path / "data" / "synthetic.parquet"
    source.parent.mkdir()
    build_parquet(BuilderConfig(source, rows=150, batch_size=40))
    split_config = SplitConfig(seed=42)

    def change(report: dict) -> None:
        report["split_config"] = {
            "train_ratio": 0.7, "validation_ratio": 0.15,
            "test_ratio": 0.15, "seed": 42,
        }
        report["lineage"] = build_lineage(
            report, saved_run / "preprocessing.json",
            dataset_lineage_from_parquet(source),
            {"algorithm": "record-split-v1", "seed": 42, "group_column": None,
             "splits": compute_split_counts(lambda s: SyntheticParquetDataset(
                 source, batch_size=64, split=s, split_config=split_config))},
        )

    _rewrite_report(saved_run, change)
    load_verified_artifacts(saved_run)
    assert verify_lineage(saved_run)["status"] == "ok"
    moved = tmp_path / "elsewhere"
    moved.mkdir()
    shutil.move(str(source), moved / "synthetic.parquet")
    assert verify_lineage(saved_run)["status"] == "unverifiable"
    assert verify_lineage(saved_run, moved)["status"] == "ok"


def test_single_pass_split_recompute_matches_per_split(
    lineage_env: dict[str, Path],
) -> None:
    from core_engine.ml_engine.lineage import (
        _recompute_split,
        _recompute_split_per_split,
    )

    report = load_verified_artifacts(lineage_env["run"]).report
    dataset = report["lineage"]["dataset"]
    fast = _recompute_split(report, dataset, lineage_env["dataset"])
    slow = _recompute_split_per_split(report, dataset, lineage_env["dataset"])
    assert fast == slow == report["lineage"]["split"]["splits"]
