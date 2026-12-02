"""POST /what-if testleri."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from core_engine.ml_engine.prediction import TabularPredictor
from fastapi_boilerplate.app.main import create_app
from tests.artifact_helpers import write_manifest

PREDICT = {"X-Predict-Key": "test-only-predict-key"}
READ_KEY = "test-only-trace-read-key"
RECORD = {"feature_1": 0.5, "feature_2": -0.5, "category_id": 0}


@pytest.fixture
def client(saved_run: Path, monkeypatch: pytest.MonkeyPatch):
    write_manifest(saved_run)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    monkeypatch.setenv("ML_TRACE_READ_KEY", READ_KEY)
    with TestClient(create_app()) as test_client:
        yield test_client


def test_numeric_feature_matches_direct_predictions(
    client: TestClient, saved_run: Path
) -> None:
    body = client.post(
        "/what-if",
        headers=PREDICT,
        json={"record": RECORD, "feature": "feature_1", "values": [-1.0, 0.5, 2.0]},
    ).json()
    predictor = TabularPredictor(saved_run)
    rows = np.array([[0.5, -0.5], [-1.0, -0.5], [0.5, -0.5], [2.0, -0.5]])
    expected = predictor.predict_proba(
        rows, np.zeros((4, 1), dtype=np.int64), feature_names=["feature_1", "feature_2"]
    )
    assert body["original_value"] == 0.5
    assert body["original_probability"] == pytest.approx(expected[0])
    assert [p["probability"] for p in body["points"]] == pytest.approx(expected[1:])
    assert body["points"][1]["change"] == pytest.approx(0.0, abs=1e-9)
    assert body["calibrated"] is False


def test_category_feature_is_supported(client: TestClient) -> None:
    response = client.post(
        "/what-if",
        headers=PREDICT,
        json={"record": RECORD, "feature": "category_id", "values": [1.0, 3.0]},
    )
    assert response.status_code == 200
    assert [p["value"] for p in response.json()["points"]] == [1.0, 3.0]


@pytest.mark.parametrize(
    "payload",
    [
        {"record": RECORD, "feature": "category_id", "values": [1.5]},
        {"record": RECORD, "feature": "category_id", "values": [4.0]},
        {"record": RECORD, "feature": "feature_9", "values": [1.0]},
        {"record": RECORD, "feature": "feature_1", "values": []},
        {"record": RECORD, "feature": "feature_1", "values": [0.0] * 33},
    ],
)
def test_invalid_requests_are_rejected(client: TestClient, payload: dict) -> None:
    assert client.post("/what-if", headers=PREDICT, json=payload).status_code == 422


def test_requires_predict_key(client: TestClient) -> None:
    payload = {"record": RECORD, "feature": "feature_1", "values": [1.0]}
    assert client.post("/what-if", json=payload).status_code in (401, 403)


def test_what_if_is_not_stored(client: TestClient) -> None:
    payload = {"record": RECORD, "feature": "feature_2", "values": [1.0]}
    assert client.post("/what-if", headers=PREDICT, json=payload).status_code == 200
    listing = client.get("/predictions", headers={"X-Trace-Read-Key": READ_KEY})
    assert listing.json()["total"] == 0
