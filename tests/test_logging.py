"""JSON loglama ve X-Request-ID testleri."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fastapi_boilerplate.app import main
from fastapi_boilerplate.app.logging_setup import (
    LOGGER_NAME,
    JsonFormatter,
    parse_log_level,
)
from fastapi_boilerplate.app.settings import AppSettings
from tests.artifact_helpers import write_manifest

PREDICT_KEY = "test-only-predict-key"
READ_KEY = "test-only-trace-read-key"
PREDICT = {"X-Predict-Key": PREDICT_KEY}
RECORD = {"feature_1": 0.5, "feature_2": -0.5, "category_id": 0}


@pytest.fixture
def client(saved_run: Path, monkeypatch: pytest.MonkeyPatch):
    write_manifest(saved_run)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    monkeypatch.setenv("ML_TRACE_READ_KEY", READ_KEY)
    with TestClient(main.create_app(), raise_server_exceptions=False) as test_client:
        yield test_client


def _records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == LOGGER_NAME]


def _json_lines(caplog: pytest.LogCaptureFixture) -> list[dict]:
    formatter = JsonFormatter()
    return [json.loads(formatter.format(r)) for r in _records(caplog)]


def test_response_has_generated_request_id(client: TestClient) -> None:
    response = client.get("/health/live")
    request_id = response.headers["X-Request-ID"]
    assert len(request_id) == 36


def test_valid_incoming_request_id_is_echoed(client: TestClient) -> None:
    response = client.get("/health/live", headers={"X-Request-ID": "abc-123"})
    assert response.headers["X-Request-ID"] == "abc-123"


@pytest.mark.parametrize(
    "bad", ["", "a" * 65, "abc 123", "abc\\x00", "../etc", "id;drop", "abc_def"]
)
def test_invalid_incoming_request_id_is_replaced(client: TestClient, bad: str) -> None:
    response = client.get("/health/live", headers={"X-Request-ID": bad})
    assert response.headers["X-Request-ID"] != bad
    assert len(response.headers["X-Request-ID"]) == 36


def test_request_log_is_json_with_required_fields(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)
    response = client.post("/predict", headers=PREDICT, json={"records": [RECORD]})
    assert response.status_code == 200
    line = [x for x in _json_lines(caplog) if x["message"] == "request"][-1]
    assert line["request_id"] == response.headers["X-Request-ID"]
    assert line["method"] == "POST"
    assert line["route"] == "/predict"
    assert line["status_code"] == 200
    assert isinstance(line["duration_ms"], float)
    assert line["level"] == "INFO"


def test_logs_contain_no_keys_body_or_query(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger=LOGGER_NAME)
    client.post(
        "/predict?secret=query-value",
        headers=PREDICT,
        json={"records": [{"feature_1": 123.456, "feature_2": -0.5, "category_id": 0}]},
    )
    text = "\n".join(
        JsonFormatter().format(r) for r in _records(caplog)
    )
    assert PREDICT_KEY not in text
    assert "query-value" not in text
    assert "secret" not in text
    assert "123.456" not in text


def test_dynamic_path_segment_is_not_logged(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)
    trace_id = "0f8fad5b-d9cb-469f-a165-70867728950e"
    response = client.get(
        f"/predictions/{trace_id}", headers={"X-Trace-Read-Key": READ_KEY}
    )
    assert response.status_code == 404
    line = [x for x in _json_lines(caplog) if x["message"] == "request"][-1]
    assert line["route"] == "/predictions/{request_id}"
    assert trace_id not in json.dumps(_json_lines(caplog))


def test_unknown_path_is_not_logged_raw(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)
    client.get("/some/private-value")
    line = [x for x in _json_lines(caplog) if x["message"] == "request"][-1]
    assert line["route"] == "<unmatched>"
    assert "private-value" not in json.dumps(line)


def test_body_limit_413_is_logged(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)
    response = client.post(
        "/predict",
        headers=PREDICT | {"Content-Length": "2000000"},
        content=b"x",
    )
    assert response.status_code == 413
    assert "X-Request-ID" in response.headers
    line = [x for x in _json_lines(caplog) if x["message"] == "request"][-1]
    assert line["status_code"] == 413
    assert line["request_id"] == response.headers["X-Request-ID"]


def test_storage_failure_503_is_logged(
    client: TestClient,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy.exc import OperationalError

    def broken_save(*args, **kwargs):
        raise OperationalError("stmt", {}, Exception("disk"))

    monkeypatch.setattr(client.app.state.trace_store, "save", broken_save)
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)
    response = client.post("/predict", headers=PREDICT, json={"records": [RECORD]})
    assert response.status_code == 503
    request_id = response.headers["X-Request-ID"]
    lines = _json_lines(caplog)
    handled = [x for x in lines if x["message"] == "handled_error"][-1]
    assert handled["request_id"] == request_id
    assert handled["error_type"] == "OperationalError"
    request_line = [x for x in lines if x["message"] == "request"][-1]
    assert request_line["status_code"] == 503
    assert request_line["level"] == "WARNING"


def test_unexpected_error_returns_500_with_matching_request_id(
    client: TestClient,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*args, **kwargs):
        raise RuntimeError("internal secret detail")

    monkeypatch.setattr(client.app.state.trace_store, "save", boom)
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)
    response = client.post(
        "/predict",
        headers=PREDICT | {"X-Request-ID": "err-42"},
        json={"records": [RECORD]},
    )
    assert response.status_code == 500
    assert response.headers["X-Request-ID"] == "err-42"
    assert "internal secret detail" not in response.text
    error_line = [x for x in _json_lines(caplog) if x["message"] == "unhandled_error"][-1]
    assert error_line["request_id"] == "err-42"
    assert error_line["error_type"] == "RuntimeError"
    assert error_line["status_code"] == 500
    assert error_line["level"] == "ERROR"


def test_repeated_app_creation_adds_single_handler(saved_run: Path, monkeypatch) -> None:
    write_manifest(saved_run)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    main.create_app()
    main.create_app()
    handlers = logging.getLogger(LOGGER_NAME).handlers
    assert len(handlers) == 1


def test_log_level_parsing() -> None:
    assert parse_log_level(None) == logging.INFO
    assert parse_log_level(" debug ") == logging.DEBUG
    with pytest.raises(ValueError):
        parse_log_level("LOUD")


def test_invalid_log_level_blocks_startup(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="ML_LOG_LEVEL"):
        AppSettings.from_env(
            {
                "ML_RUN_DIR": str(tmp_path),
                "ML_TRACE_DB": str(tmp_path / "t.db"),
                "ML_LOG_LEVEL": "LOUD",
            }
        )
