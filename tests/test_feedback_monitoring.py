"""Faz 1 API testleri: geri bildirim, performans, girdi saklama, ayarlar, drift."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

from core_engine.ml_engine.calibration import brier_score, expected_calibration_error
from core_engine.ml_engine.drift_reference import build_reference, write_reference
from core_engine.ml_engine.registry import manifest_sha256
from core_engine.tracing.store import PredictionTraceStore
from fastapi_boilerplate.app.main import create_app
from fastapi_boilerplate.app.settings import AppSettings
from tests.artifact_helpers import write_manifest
from tests.test_calibration_bundle import _prepare

READ = {"X-Trace-Read-Key": "test-only-trace-read-key"}
PREDICT = {"X-Predict-Key": "test-only-predict-key"}
FEEDBACK = {"X-Feedback-Key": "test-only-feedback-key"}
RECORD = {"feature_1": 0.5, "feature_2": -0.5, "category_id": 0}


@pytest.fixture
def configured(saved_run: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    write_manifest(saved_run)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    monkeypatch.setenv("ML_TRACE_READ_KEY", READ["X-Trace-Read-Key"])
    monkeypatch.setenv("ML_FEEDBACK_KEY", FEEDBACK["X-Feedback-Key"])
    return saved_run


def _predict(client: TestClient, records: int = 2) -> str:
    response = client.post("/predict", headers=PREDICT, json={"records": [RECORD] * records})
    assert response.status_code == 200
    return response.json()["request_id"]


def test_feedback_status_codes(configured: Path) -> None:
    with TestClient(create_app()) as client:
        request_id = _predict(client)
        body = {"request_id": request_id, "record_index": 1, "label": 1, "source": "ops"}
        created = client.post("/feedback", headers=FEEDBACK, json=body)
        assert created.status_code == 201
        assert created.json()["model_sha256"] == manifest_sha256(configured)
        assert created.json()["label"] == 1
        again = client.post("/feedback", headers=FEEDBACK, json={**body, "label": 0})
        assert again.status_code == 409
        assert client.post("/feedback", json=body).status_code == 401
        assert client.post("/feedback", headers=READ, json=body).status_code == 401
        assert client.post(
            "/feedback", headers={"X-Feedback-Key": "wrong"}, json=body
        ).status_code == 401
        assert client.post(
            "/feedback", headers=FEEDBACK, json={**body, "request_id": str(uuid4())}
        ).status_code == 404
        assert client.post(
            "/feedback", headers=FEEDBACK, json={**body, "record_index": 2}
        ).status_code == 404
        for bad in (
            {**body, "label": 2},
            {**body, "label": True},
            {**body, "record_index": -1},
            {**body, "request_id": "not-a-uuid"},
            {**body, "source": "x" * 65},
            {**body, "extra": 1},
        ):
            assert client.post("/feedback", headers=FEEDBACK, json=bad).status_code == 422
    with sqlite3.connect(Path(__import__("os").environ["ML_TRACE_DB"])) as connection:
        assert connection.execute("SELECT label FROM prediction_feedback").fetchall() == [(1,)]


def test_feedback_unconfigured_is_closed(
    configured: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ML_FEEDBACK_KEY")
    with TestClient(create_app()) as client:
        request_id = _predict(client)
        response = client.post(
            "/feedback", headers=FEEDBACK,
            json={"request_id": request_id, "record_index": 0, "label": 0},
        )
    assert response.status_code == 503


def test_feedback_for_other_model_keeps_trace_sha(configured: Path) -> None:
    import os

    other = "b" * 64
    with TestClient(create_app()) as client:
        store = PredictionTraceStore(os.environ["ML_TRACE_DB"])
        request_id = str(uuid4())
        store.save(request_id, "old", [0.3], model_sha256=other)
        store.close()
        response = client.post(
            "/feedback", headers=FEEDBACK,
            json={"request_id": request_id, "record_index": 0, "label": 1},
        )
        perf = client.get("/monitoring/performance", headers=READ).json()
    assert response.status_code == 201
    assert response.json()["model_sha256"] == other
    assert perf["n_labeled"] == 0


def _seed(path: str, sha: str, count: int, labeled: int, rng: np.random.Generator,
          calibration_sha256: str | None = None) -> tuple[list[float], list[int]]:
    store = PredictionTraceStore(path)
    probabilities = rng.uniform(size=count).round(6).tolist()
    labels = (rng.uniform(size=count) < np.asarray(probabilities)).astype(int).tolist()
    for index, (p, y) in enumerate(zip(probabilities, labels, strict=True)):
        request_id = str(uuid4())
        store.save(request_id, "run", [p], calibrated=calibration_sha256 is not None,
                   model_sha256=sha, calibration_sha256=calibration_sha256)
        if index < labeled:
            store.add_feedback(request_id, 0, y)
    store.close()
    return probabilities[:labeled], labels[:labeled]


def test_performance_requires_minimum_labels(configured: Path) -> None:
    import os

    rng = np.random.default_rng(0)
    _seed(os.environ["ML_TRACE_DB"], manifest_sha256(configured), 120, 99, rng)
    with TestClient(create_app()) as client:
        assert client.get("/monitoring/performance").status_code in (401, 403)
        body = client.get("/monitoring/performance", headers=READ).json()
    assert body["reliable"] is False
    assert body["n_labeled"] == 99 and body["records"] == 120
    assert body["label_coverage"] == pytest.approx(99 / 120)
    assert body["accuracy"] is None and body["brier"] is None and body["ece"] is None
    assert body["errors"] is None


def test_performance_metrics_use_only_labeled_served_rows(configured: Path) -> None:
    import os

    path = os.environ["ML_TRACE_DB"]
    rng = np.random.default_rng(1)
    sha = manifest_sha256(configured)
    _seed(path, "c" * 64, 50, 50, rng)  # başka model: yok sayılır
    probabilities, labels = _seed(path, sha, 200, 150, rng)
    with TestClient(create_app()) as client:
        body = client.get("/monitoring/performance?last=1000", headers=READ).json()
    p, y = np.asarray(probabilities), np.asarray(labels, dtype=float)
    assert body["reliable"] is True
    assert body["n_labeled"] == 150 and body["records"] == 200
    assert body["brier"] == pytest.approx(brier_score(p, y))
    assert body["ece"] == pytest.approx(expected_calibration_error(p, y))
    errors = int(np.sum((p >= 0.5) != (y == 1)))
    assert body["errors"] == errors
    assert body["accuracy"] == pytest.approx(1 - errors / 150)


def test_calibration_hash_is_recorded_and_filters_performance(
    saved_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import os
    import shutil

    from core_engine.ml_engine.calibration_bundle import load_bound_calibration
    from core_engine.security.integrity import build_manifest

    first = _prepare(saved_run)
    second = tmp_path / "calibration2"
    shutil.copytree(first, second)
    (second / "calibration.json").write_text(
        (first / "calibration.json").read_text(encoding="utf-8").replace("2.0", "3.0"),
        encoding="utf-8",
    )
    manifest = build_manifest(second, ["calibration.json", "binding.json"])
    (second / "integrity_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    sha_first = load_bound_calibration(first, saved_run).bundle_sha256
    sha_second = load_bound_calibration(second, saved_run).bundle_sha256
    assert sha_first != sha_second

    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    monkeypatch.setenv("ML_TRACE_READ_KEY", READ["X-Trace-Read-Key"])
    monkeypatch.setenv("ML_CALIBRATION_DIR", str(first))
    with TestClient(create_app()) as client:
        id_first = _predict(client, 1)
        assert client.get(f"/predictions/{id_first}", headers=READ).json()[
            "calibration_sha256"] == sha_first
    rng = np.random.default_rng(2)
    _seed(os.environ["ML_TRACE_DB"], manifest_sha256(saved_run), 100, 100, rng, sha_first)
    monkeypatch.setenv("ML_CALIBRATION_DIR", str(second))
    with TestClient(create_app()) as client:
        id_second = _predict(client, 1)
        assert client.get(f"/predictions/{id_second}", headers=READ).json()[
            "calibration_sha256"] == sha_second
        assert client.get("/monitoring/performance", headers=READ).json()["n_labeled"] == 0
    monkeypatch.setenv("ML_CALIBRATION_DIR", str(first))
    with TestClient(create_app()) as client:
        body = client.get("/monitoring/performance", headers=READ).json()
    assert body["n_labeled"] == 100 and body["reliable"] is True
    monkeypatch.delenv("ML_CALIBRATION_DIR")
    with TestClient(create_app()) as client:
        id_plain = _predict(client, 1)
        trace = client.get(f"/predictions/{id_plain}", headers=READ).json()
        assert client.get("/monitoring/performance", headers=READ).json()["n_labeled"] == 0
    assert trace["calibration_sha256"] is None


def test_inputs_not_stored_by_default(configured: Path) -> None:
    import os

    with TestClient(create_app()) as client:
        request_id = _predict(client)
        trace = client.get(f"/predictions/{request_id}", headers=READ).json()
    assert trace["inputs"] is None
    with sqlite3.connect(os.environ["ML_TRACE_DB"]) as connection:
        assert connection.execute("SELECT COUNT(*) FROM prediction_inputs").fetchone() == (0,)


def test_inputs_stored_with_allowlisted_fields_only(
    configured: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import os

    monkeypatch.setenv("ML_STORE_INPUTS", "true")
    with TestClient(create_app()) as client:
        request_id = _predict(client)
        assert client.get(f"/predictions/{request_id}").status_code in (401, 403)
        trace = client.get(f"/predictions/{request_id}", headers=READ).json()
    expected = {"numerical": {"feature_1": 0.5, "feature_2": -0.5},
                "categorical": {"category_id": 0}}
    assert trace["inputs"] == [expected, expected]
    with sqlite3.connect(os.environ["ML_TRACE_DB"]) as connection:
        rows = connection.execute(
            "SELECT record_index, numerical, categorical FROM prediction_inputs"
        ).fetchall()
    assert len(rows) == 2
    assert "-0.5" not in caplog.text and "feature_1" not in caplog.text


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"ML_STORE_INPUTS": "yes"}, "ML_STORE_INPUTS"),
        ({"ML_INPUT_RETENTION_DAYS": "0"}, "ML_INPUT_RETENTION_DAYS"),
        ({"ML_INPUT_RETENTION_DAYS": "abc"}, "ML_INPUT_RETENTION_DAYS"),
        ({"ML_FEEDBACK_KEY": "k", "ML_PREDICT_KEY": "k"}, "ML_FEEDBACK_KEY"),
        ({"ML_FEEDBACK_KEY": "k", "ML_TRACE_READ_KEY": "k"}, "ML_FEEDBACK_KEY"),
    ],
)
def test_settings_validation(env: dict[str, str], message: str) -> None:
    base = {"ML_RUN_DIR": "run", "ML_TRACE_DB": "t.db"}
    with pytest.raises(ValueError, match=message):
        AppSettings.from_env(base | env)


def test_settings_accept_valid_values() -> None:
    base = {"ML_RUN_DIR": "run", "ML_TRACE_DB": "t.db"}
    assert AppSettings.from_env(base).store_inputs is False
    assert AppSettings.from_env(base).input_retention_days is None
    for text, value in (("true", True), ("1", True), ("FALSE", False), ("0", False)):
        assert AppSettings.from_env(base | {"ML_STORE_INPUTS": text}).store_inputs is value
    settings = AppSettings.from_env(base | {"ML_INPUT_RETENTION_DAYS": "30"})
    assert settings.input_retention_days == 30


def _drift_setup(saved_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                 with_features: bool) -> None:
    rng = np.random.default_rng(3)
    payload = build_reference(
        manifest_sha256(saved_run),
        rng.uniform(size=500).tolist(),
        False,
        feature_values=(
            {"feature_1": rng.normal(size=500).tolist(),
             "feature_2": rng.normal(size=500).tolist()}
            if with_features else None
        ),
    )
    out = tmp_path / ("drift_f" if with_features else "drift_old")
    write_reference(out, payload)
    monkeypatch.setenv("ML_DRIFT_REFERENCE_DIR", str(out))


def test_drift_last_limits_records(
    configured: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _drift_setup(configured, tmp_path, monkeypatch, False)
    with TestClient(create_app()) as client:
        for _ in range(3):
            _predict(client, 5)
        body = client.get("/monitoring/drift?last=7", headers=READ).json()
    assert body["records"] == 7 and body["requests"] == 2


def test_feature_psi_with_new_reference_and_inputs(
    configured: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ML_STORE_INPUTS", "1")
    _drift_setup(configured, tmp_path, monkeypatch, True)
    with TestClient(create_app()) as client:
        _predict(client, 4)
        body = client.get("/monitoring/drift", headers=READ).json()
    assert set(body["features"]) == {"feature_1", "feature_2"}
    assert body["features"]["feature_1"]["records"] == 4
    assert body["features"]["feature_1"]["psi"] >= 0
    assert body["features"]["feature_1"]["level"] in {"stable", "warning", "drift"}


def test_feature_psi_absent_with_old_reference(
    configured: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ML_STORE_INPUTS", "1")
    _drift_setup(configured, tmp_path, monkeypatch, False)
    with TestClient(create_app()) as client:
        _predict(client, 4)
        body = client.get("/monitoring/drift", headers=READ).json()
    assert body["features"] is None
    assert body["records"] == 4 and body["probability_psi"] is not None
