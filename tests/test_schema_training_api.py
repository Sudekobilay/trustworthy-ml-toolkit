"""Phase 3b: ingested dataset -> training -> schema-validated API (no network)."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from core_engine.data_pipeline.ingest import ingest_csv
from core_engine.data_pipeline.ingested_dataset import IngestedParquetDataset
from core_engine.data_pipeline.schema import DatasetSchema
from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.metadata import read_artifact_metadata
from core_engine.ml_engine.prediction import TabularPredictor
from core_engine.ml_engine.schema_training import TrainingConfig, train_from_dataset
from core_engine.security.integrity import build_manifest
from fastapi_boilerplate.app.main import create_app

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
sys.path.insert(0, str(EXAMPLES))

import download_adult  # noqa: E402

PREDICT = {"X-Predict-Key": "test-only-predict-key"}
ADULT_SCHEMA = EXAMPLES / "adult_schema.json"

RECORD = {
    "age": 39,
    "workclass": "State-gov",
    "fnlwgt": 77516,
    "education": "Bachelors",
    "education_num": 13,
    "marital_status": "Never-married",
    "occupation": "Adm-clerical",
    "relationship": "Not-in-family",
    "capital_gain": 2174,
    "capital_loss": 0,
    "hours_per_week": 40,
    "native_country": "United-States",
}


def _raw_adult_rows(count: int, seed: int = 0) -> str:
    """Synthetic rows in the raw UCI format (comma + space, no header)."""
    rng = random.Random(seed)
    schema = DatasetSchema.load(ADULT_SCHEMA)
    lines = []
    for _ in range(count):
        values = []
        for column in download_adult.ADULT_COLUMNS:
            spec = schema.column(column)
            if spec.categories is not None:
                values.append(str(rng.choice(spec.categories)))
            elif spec.role == "target":
                values.append(rng.choice(["<=50K", ">50K"]))
            else:
                low = int(spec.min or 0)
                high = int(spec.max) if spec.max is not None else 100_000
                values.append(str(rng.randint(low, high)))
        lines.append(", ".join(values))
    return "\n".join(lines) + "\n\n"


@pytest.fixture(scope="module")
def adult_run(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("adult")
    raw = root / "raw" / "adult.data"
    raw.parent.mkdir()
    raw.write_text(_raw_adult_rows(240), encoding="utf-8")
    out = root / "download"
    code = download_adult.main(
        ["--out", str(out), "--raw", str(raw),
         "--sha256", download_adult.sha256_file(raw)]
    )
    assert code == 0
    dataset = root / "ingested"
    ingest_csv(out / "adult.csv", DatasetSchema.load(ADULT_SCHEMA), dataset)
    run = train_from_dataset(
        dataset, root / "runs", TrainingConfig(epochs=2, batch_size=64)
    )
    return {"root": root, "dataset": dataset, "run": run, "csv": out / "adult.csv"}


# Download script ------------------------------------------------------------
def test_download_script_rejects_wrong_or_missing_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ADULT_SHA256", raising=False)
    raw = tmp_path / "raw.data"
    raw.write_text(_raw_adult_rows(3), encoding="utf-8")
    out = tmp_path / "out"
    assert download_adult.main(["--out", str(out), "--raw", str(raw)]) == 2
    assert download_adult.main(
        ["--out", str(out), "--raw", str(raw), "--sha256", "0" * 64]
    ) == 1
    assert not (out / "adult.csv").exists()
    assert not (out / "adult.data").exists()
    with pytest.raises(ValueError):
        download_adult.normalize_sha256("abc")
    with pytest.raises(ValueError):
        download_adult.download("http://example.invalid/x", tmp_path / "x")


def test_convert_strips_whitespace_and_test_label_dot(tmp_path: Path) -> None:
    raw = tmp_path / "adult.test"
    row = _raw_adult_rows(1).strip().replace("<=50K", "<=50K.").replace(
        ">50K", ">50K."
    )
    raw.write_text("|1x3 Cross validator\n" + row + "\n", encoding="utf-8")
    out = tmp_path / "adult.csv"
    assert download_adult.convert_adult(raw, out) == 1
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == download_adult.ADULT_COLUMNS
    assert " " not in lines[1].split(",")[1]
    assert lines[1].split(",")[-1] in ("<=50K", ">50K")


# Training ------------------------------------------------------------------
def test_ingested_dataset_splits_are_disjoint(adult_run: dict[str, Path]) -> None:
    ids = {}
    for split in ("train", "validation", "test"):
        ids[split] = {
            int(i)
            for batch in IngestedParquetDataset(adult_run["dataset"], 50, split)
            for i in batch["record_id"].tolist()
        }
    assert sum(len(v) for v in ids.values()) == 240
    assert not ids["train"] & ids["validation"]
    batch = next(iter(IngestedParquetDataset(adult_run["dataset"], 50)))
    assert batch["numerical"].shape[1] == 6
    assert batch["categorical"].shape[1] == 6  # race/sex are sensitive, not inputs
    assert set(batch["target"].tolist()) <= {0.0, 1.0}


def test_run_binds_schema(adult_run: dict[str, Path]) -> None:
    run = adult_run["run"]
    schema = DatasetSchema.load(ADULT_SCHEMA)
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    assert report["dataset_schema_sha256"] == schema.schema_sha256
    assert report["categorical_feature_names"] == [
        c.name for c in schema.categorical_features
    ]
    assert report["test_evaluated"] is False
    loaded = load_verified_artifacts(run)
    assert loaded.schema == schema
    metadata = read_artifact_metadata(run)
    assert metadata.source_sha256 == report["dataset"]["parquet_sha256"]


def test_tampered_schema_is_rejected(adult_run: dict[str, Path], tmp_path: Path) -> None:
    import shutil

    run = tmp_path / "run"
    shutil.copytree(adult_run["run"], run)
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    report["dataset_schema"]["columns"][1]["categories"].reverse()
    (run / "report.json").write_text(json.dumps(report), encoding="utf-8")
    manifest = build_manifest(run, ["model_state.pt", "preprocessing.json", "report.json"])
    (run / "integrity_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        load_verified_artifacts(run)


def test_training_refuses_tampered_dataset(adult_run: dict[str, Path], tmp_path: Path) -> None:
    import shutil

    from core_engine.security.integrity import IntegrityError

    dataset = tmp_path / "ds"
    shutil.copytree(adult_run["dataset"], dataset)
    (dataset / "schema.json").write_text(
        (dataset / "schema.json").read_text(encoding="utf-8").replace("Private", "Privat"),
        encoding="utf-8",
    )
    with pytest.raises(IntegrityError):
        train_from_dataset(dataset, tmp_path / "runs", TrainingConfig(epochs=1))
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())


def test_train_cli(adult_run: dict[str, Path], tmp_path: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    result = subprocess.run(
        [sys.executable, str(EXAMPLES / "train_from_dataset.py"),
         "--dataset", str(adult_run["dataset"]), "--runs-root", str(tmp_path),
         "--epochs", "1", "--batch-size", "64"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Run directory:" in result.stdout


# API -----------------------------------------------------------------------
@pytest.fixture
def client(adult_run: dict[str, Path], monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ML_RUN_DIR", str(adult_run["run"]))
    with TestClient(create_app()) as test_client:
        yield test_client


def _direct(run: Path, records: list[dict]) -> np.ndarray:
    predictor = TabularPredictor(run)
    schema = predictor.schema
    assert schema is not None
    numerical = [[r[c.name] for c in schema.numerical_features] for r in records]
    categorical = [
        [schema.encode_category(c.name, r[c.name]) for c in schema.categorical_features]
        for r in records
    ]
    return predictor.predict_proba(
        np.asarray(numerical, dtype=np.float64),
        np.asarray(categorical, dtype=np.int64),
        feature_names=[c.name for c in schema.numerical_features],
    )


def test_predict_accepts_string_categories(
    client: TestClient, adult_run: dict[str, Path]
) -> None:
    other = {**RECORD, "workclass": "?", "age": 50}
    response = client.post(
        "/predict", json={"records": [RECORD, other]}, headers=PREDICT
    )
    assert response.status_code == 200, response.text
    expected = _direct(adult_run["run"], [RECORD, other])
    assert np.allclose(response.json()["probabilities"], expected, atol=1e-6)


def test_model_info_exposes_schema(client: TestClient) -> None:
    info = client.get("/model/info").json()
    assert info["schema_name"] == "adult"
    assert info["schema_sha256"] == DatasetSchema.load(ADULT_SCHEMA).schema_sha256
    assert "workclass" in info["categorical_features"]
    assert "age" in info["numerical_features"]


@pytest.mark.parametrize(
    "record",
    [
        {**RECORD, "workclass": "Astronaut"},  # unknown category
        {**RECORD, "workclass": 0},  # integer code instead of value
        {**RECORD, "age": 500},  # out of schema range
        {**RECORD, "age": "39"},  # wrong type
        {**RECORD, "race": "White"},  # sensitive column is not an input
        {k: v for k, v in RECORD.items() if k != "age"},  # missing feature
        {"feature_1": 0.1, "feature_2": 0.2, "category_id": 1},  # legacy format
    ],
)
def test_predict_rejects_invalid_records(client: TestClient, record: dict) -> None:
    response = client.post("/predict", json={"records": [record]}, headers=PREDICT)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][:3] == ["body", "records", 0]


def test_what_if_with_string_category(
    client: TestClient, adult_run: dict[str, Path]
) -> None:
    response = client.post(
        "/what-if",
        json={"record": RECORD, "feature": "education", "values": ["Masters", "9th"]},
        headers=PREDICT,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["original_value"] == "Bachelors"
    expected = _direct(
        adult_run["run"],
        [{**RECORD, "education": "Masters"}, {**RECORD, "education": "9th"}],
    )
    assert [p["value"] for p in body["points"]] == ["Masters", "9th"]
    assert np.allclose([p["probability"] for p in body["points"]], expected, atol=1e-6)

    numeric = client.post(
        "/what-if",
        json={"record": RECORD, "feature": "age", "values": [20, 60]},
        headers=PREDICT,
    )
    assert numeric.status_code == 200, numeric.text
    assert numeric.json()["original_value"] == 39


@pytest.mark.parametrize(
    "payload",
    [
        {"record": RECORD, "feature": "education", "values": ["Unknown"]},
        {"record": RECORD, "feature": "race", "values": ["White"]},
        {"record": RECORD, "feature": "category_id", "values": [1]},
        {"record": RECORD, "feature": "age", "values": [-5]},
    ],
)
def test_what_if_rejects_invalid(client: TestClient, payload: dict) -> None:
    response = client.post("/what-if", json=payload, headers=PREDICT)
    assert response.status_code == 422


def test_explain_validates_against_schema(client: TestClient) -> None:
    bad = client.post(
        "/explain", json={"records": [{**RECORD, "workclass": "Astronaut"}]},
        headers=PREDICT,
    )
    assert bad.status_code == 422
    # Valid record, but no explanation background configured.
    good = client.post("/explain", json={"records": [RECORD]}, headers=PREDICT)
    assert good.status_code == 503


def test_invalid_json_body_is_422(client: TestClient) -> None:
    response = client.post(
        "/predict", content=b"{not json", headers={**PREDICT,
                                                   "Content-Type": "application/json"}
    )
    assert response.status_code == 422
