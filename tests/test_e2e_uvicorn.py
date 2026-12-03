"""Gercek uvicorn sureci ile uctan uca test: predict -> feedback -> monitoring.

TestClient yerine ayri bir surec ve gercek TCP soketi kullanilir. uvicorn
kurulu degilse atlanir; `-m "not integration"` ile de devre disi birakilabilir.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from uuid import UUID

import pytest

pytest.importorskip("uvicorn")

from tests.artifact_helpers import write_manifest  # noqa: E402

pytestmark = pytest.mark.integration

PREDICT_KEY = "e2e-only-predict-key"
READ_KEY = "e2e-only-read-key"
FEEDBACK_KEY = "e2e-only-feedback-key"
RECORD = {"feature_1": 0.5, "feature_2": -0.5, "category_id": 0}
REPO_ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _call(
    base: str,
    method: str,
    path: str,
    headers: dict[str, str] | None = None,
    body: object | None = None,
) -> tuple[int, dict[str, str], object]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        base + path, data=data, method=method, headers=dict(headers or {})
    )
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, dict(response.headers), json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), json.loads(error.read() or b"null")


@pytest.fixture
def server(saved_run: Path, tmp_path: Path):
    write_manifest(saved_run)
    port = _free_port()
    database = tmp_path / "e2e" / "traces.db"
    env = {
        **os.environ,
        "ML_RUN_DIR": str(saved_run),
        "ML_TRACE_DB": str(database),
        "ML_PREDICT_KEY": PREDICT_KEY,
        "ML_TRACE_READ_KEY": READ_KEY,
        "ML_FEEDBACK_KEY": FEEDBACK_KEY,
        "PYTHONUNBUFFERED": "1",
    }
    log_path = tmp_path / "uvicorn.log"
    log = open(log_path, "wb")  # noqa: SIM115 - surecin omru boyunca acik
    process = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn", "--factory",
            "fastapi_boilerplate.app.main:create_app",
            "--host", "127.0.0.1", "--port", str(port), "--workers", "1",
        ],
        cwd=REPO_ROOT,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 60
        while True:
            if process.poll() is not None:
                pytest.fail(
                    "uvicorn erken kapandi:\n" + log_path.read_text(errors="replace")
                )
            try:
                if _call(base, "GET", "/health/ready")[0] == 200:
                    break
            except OSError:
                pass
            if time.monotonic() > deadline:
                pytest.fail("uvicorn hazir olmadi:\n" + log_path.read_text(errors="replace"))
            time.sleep(0.2)
        yield base, database
    finally:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=15)
        log.close()


def test_predict_feedback_monitoring_over_real_http(server) -> None:
    base, database = server
    predict = {"X-Predict-Key": PREDICT_KEY}
    read = {"X-Trace-Read-Key": READ_KEY}
    feedback = {"X-Feedback-Key": FEEDBACK_KEY}

    status, headers, live = _call(base, "GET", "/health/live")
    assert (status, live) == (200, {"status": "alive"})

    client_id = "0b6f7c1e-1111-4222-8333-444455556666"
    status, headers, body = _call(
        base, "POST", "/predict",
        {**predict, "X-Request-ID": client_id},
        {"records": [RECORD, RECORD]},
    )
    assert status == 200, body
    request_id = body["request_id"]
    UUID(request_id)
    # Gecerli istemci kimligi yanitta aynen geri doner.
    response_ids = {k.lower(): v for k, v in headers.items()}
    assert response_ids["x-request-id"] == client_id
    probabilities = body["probabilities"]
    assert len(probabilities) == 2

    status, _, created = _call(
        base, "POST", "/feedback", feedback,
        {"request_id": request_id, "record_index": 0, "label": 1, "source": "e2e"},
    )
    assert status == 201, created
    assert created["label"] == 1
    status, _, _ = _call(
        base, "POST", "/feedback", feedback,
        {"request_id": request_id, "record_index": 0, "label": 0},
    )
    assert status == 409

    status, _, perf = _call(base, "GET", "/monitoring/performance", read)
    assert status == 200, perf
    assert perf["n_labeled"] == 1

    status, _, listing = _call(base, "GET", "/predictions?limit=5", read)
    assert status == 200, listing
    assert any(item["request_id"] == request_id for item in listing["items"])

    status, _, trace = _call(base, "GET", f"/predictions/{request_id}", read)
    assert status == 200, trace
    assert trace["probabilities"] == pytest.approx(probabilities, abs=1e-6)

    # Anahtarsiz okuma kapali.
    assert _call(base, "GET", "/predictions", None)[0] == 401
    # Veritabani yalnizca gecici klasorde olusturuldu ve head'e migrate edildi.
    assert database.exists()
