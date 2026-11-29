"""Tahmin kayıtlarının API üzerinden erişim kontrolü."""

from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from core_engine.tracing.store import PredictionTraceStore
from fastapi_boilerplate.app import main

TEST_KEY = "test-only-trace-read-key"


@pytest.fixture
def trace_client(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    database_path = tmp_path / "access_test.db"
    request_id = str(uuid4())

    store = PredictionTraceStore(database_path)
    try:
        store.save(request_id, "test-model", [0.25, 0.75])
    finally:
        store.close()

    class FakePredictor:
        def __init__(self, directory: Path) -> None:
            pass

    monkeypatch.setenv("ML_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("ML_TRACE_DB", str(database_path))
    monkeypatch.setenv("ML_TRACE_READ_KEY", TEST_KEY)
    monkeypatch.setattr(main, "TabularPredictor", FakePredictor)

    with TestClient(main.create_app()) as client:
        yield client, request_id


def test_authorized_client_can_read_trace(trace_client) -> None:
    client, request_id = trace_client

    response = client.get(
        f"/predictions/{request_id}",
        headers={"X-Trace-Read-Key": TEST_KEY},
    )

    assert response.status_code == 200
    assert response.json()["request_id"] == request_id
    assert response.json()["probabilities"] == [0.25, 0.75]
    # OOD olmadan kaydedilmiş kayıt geriye uyumlu biçimde None döner.
    assert response.json()["ood"] is None


@pytest.mark.parametrize("provided_key", [None, "wrong-key"])
def test_missing_or_wrong_key_is_rejected(
    trace_client,
    provided_key: str | None,
) -> None:
    client, request_id = trace_client
    headers = (
        {} if provided_key is None
        else {"X-Trace-Read-Key": provided_key}
    )

    response = client.get(
        f"/predictions/{request_id}",
        headers=headers,
    )

    assert response.status_code == 401
    assert "probabilities" not in response.json()


def test_unknown_trace_returns_404(trace_client) -> None:
    client, _ = trace_client

    response = client.get(
        f"/predictions/{uuid4()}",
        headers={"X-Trace-Read-Key": TEST_KEY},
    )

    assert response.status_code == 404


def test_invalid_uuid_returns_422(trace_client) -> None:
    client, _ = trace_client

    response = client.get(
        "/predictions/not-a-uuid",
        headers={"X-Trace-Read-Key": TEST_KEY},
    )

    assert response.status_code == 422


def test_unconfigured_access_is_closed(
    trace_client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, request_id = trace_client
    monkeypatch.delenv("ML_TRACE_READ_KEY")

    response = client.get(
        f"/predictions/{request_id}",
        headers={"X-Trace-Read-Key": TEST_KEY},
    )

    assert response.status_code == 503

def test_prediction_key_cannot_read_traces(trace_client) -> None:
    """Tahmin oluşturma anahtarı kayıt okuma izni vermemeli."""
    client, request_id = trace_client

    response = client.get(
        f"/predictions/{request_id}",
        headers={"X-Trace-Read-Key": "test-only-predict-key"},
    )

    assert response.status_code == 401