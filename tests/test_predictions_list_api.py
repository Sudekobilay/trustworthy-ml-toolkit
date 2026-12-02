"""GET /predictions (sayfali liste) testleri."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fastapi_boilerplate.app.main import create_app
from tests.artifact_helpers import write_manifest

READ_KEY = "test-only-trace-read-key"
READ = {"X-Trace-Read-Key": READ_KEY}
PREDICT = {"X-Predict-Key": "test-only-predict-key"}
RECORD = {"feature_1": 0.5, "feature_2": -0.5, "category_id": 0}


@pytest.fixture
def client(saved_run: Path, monkeypatch: pytest.MonkeyPatch):
    write_manifest(saved_run)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    monkeypatch.setenv("ML_TRACE_READ_KEY", READ_KEY)
    with TestClient(create_app()) as test_client:
        yield test_client


def _predict(client: TestClient, count: int) -> str:
    body = client.post(
        "/predict", headers=PREDICT, json={"records": [RECORD] * count}
    ).json()
    return body["request_id"]


def test_lists_newest_first_with_paging(client: TestClient) -> None:
    ids = [_predict(client, n) for n in (1, 2, 3)]
    first = client.get("/predictions?limit=2", headers=READ).json()
    second = client.get("/predictions?limit=2&offset=2", headers=READ).json()
    assert first["total"] == 3
    assert len(first["items"]) == 2 and len(second["items"]) == 1
    listed = [item["request_id"] for item in first["items"] + second["items"]]
    assert sorted(listed) == sorted(ids)
    times = [item["created_at_utc"] for item in first["items"] + second["items"]]
    assert times == sorted(times, reverse=True)
    counts = {item["request_id"]: item["record_count"] for item in first["items"] + second["items"]}
    assert counts == {ids[0]: 1, ids[1]: 2, ids[2]: 3}


def test_empty_database_returns_empty_page(client: TestClient) -> None:
    body = client.get("/predictions", headers=READ).json()
    assert body == {"total": 0, "limit": 20, "offset": 0, "items": []}


def test_requires_read_key(client: TestClient) -> None:
    assert client.get("/predictions").status_code in (401, 403)
    assert client.get("/predictions", headers=PREDICT).status_code in (401, 403)


@pytest.mark.parametrize("query", ["limit=0", "limit=101", "offset=-1", "limit=abc"])
def test_invalid_paging_is_rejected(client: TestClient, query: str) -> None:
    assert client.get(f"/predictions?{query}", headers=READ).status_code == 422


def test_detail_endpoint_still_works(client: TestClient) -> None:
    request_id = _predict(client, 1)
    response = client.get(f"/predictions/{request_id}", headers=READ)
    assert response.status_code == 200
    assert response.json()["request_id"] == request_id
