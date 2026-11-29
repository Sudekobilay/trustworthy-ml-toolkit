"""API doğrulaması ve başlangıç yaşam döngüsü testleri."""

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from core_engine.security.rate_limit import SlidingWindowLimiter
from fastapi_boilerplate.app import main


@pytest.fixture
def client(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    calls: list[Path] = []

    class FakePredictor:
        def __init__(self, directory: Path) -> None:
            calls.append(directory)

        def predict_proba(
            self,
            numerical: np.ndarray,
            categorical: np.ndarray,
            feature_names: list[str],
        ) -> np.ndarray:
            np.testing.assert_array_equal(numerical, [[0.5, -0.5]])
            np.testing.assert_array_equal(categorical, [[0]])
            assert feature_names == ["feature_1", "feature_2"]
            return np.array([0.7], dtype=np.float32)

    monkeypatch.setenv("ML_RUN_DIR", str(tmp_path))
    monkeypatch.setattr(main, "TabularPredictor", FakePredictor)

    with TestClient(main.create_app()) as test_client:
        yield test_client, calls


def test_health_and_single_model_load(client) -> None:
    test_client, calls = client

    assert test_client.get("/health/live").json() == {"status": "alive"}
    assert test_client.get("/health/ready").status_code == 200
    assert test_client.get("/health/ready").status_code == 200
    assert len(calls) == 1


def test_prediction_response(client) -> None:
    test_client, _ = client

    response = test_client.post(
        "/predict",
          headers={"X-Predict-Key": "test-only-predict-key"},
        json={
            "records": [
                {
                    "feature_1": 0.5,
                    "feature_2": -0.5,
                    "category_id": 0,
                }
            ]
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["probabilities"] == pytest.approx([0.7])
    assert result["calibrated"] is False
    assert result["request_id"]
    # 0.7 olasılığın payı 0.2: 0.10 <= 0.2 < 0.30 -> uncertain
    assert result["trust"] == {
        "policy": "probability_margin_v1",
        "abstain_margin": 0.10,
        "reliable_margin": 0.30,
        "statuses": ["uncertain"],
    }


@pytest.mark.parametrize(
    "payload",
    [
        {"records": []},
        {"records": [{"feature_1": 0.5, "feature_2": 0.0, "category_id": 4}]},
        {"records": [{"feature_1": 0.5, "feature_2": 0.0, "category_id": 1.9}]},
        {
            "records": [
                {
                    "feature_1": 0.5,
                    "feature_2": 0.0,
                    "category_id": 0,
                    "unexpected": True,
                }
            ]
        },
    ],
)
def test_invalid_requests_are_rejected(client, payload: dict) -> None:
    test_client, _ = client
    response = test_client.post(
        "/predict",
        headers={"X-Predict-Key": "test-only-predict-key"},
        json=payload,
    )
    assert response.status_code == 422


def test_missing_model_configuration_prevents_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ML_RUN_DIR", raising=False)

    with pytest.raises(ValueError, match="ML_RUN_DIR"):
        with TestClient(main.create_app()):
            pass

@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"X-Predict-Key": "wrong-key"},
        {"X-Trace-Read-Key": "test-only-predict-key"},
    ],
)
def test_prediction_requires_its_own_key(
    client,
    headers: dict[str, str],
) -> None:
    """Eksik, yanlış veya yanlış header'daki anahtar kabul edilmemeli."""
    test_client, _ = client

    response = test_client.post(
        "/predict",
        headers=headers,
        json={
            "records": [
                {
                    "feature_1": 0.5,
                    "feature_2": -0.5,
                    "category_id": 0,
                }
            ]
        },
    )

    assert response.status_code == 401


def test_prediction_access_is_closed_when_unconfigured(
    client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    test_client, _ = client
    monkeypatch.delenv("ML_PREDICT_KEY")

    response = test_client.post(
        "/predict",
        headers={"X-Predict-Key": "test-only-predict-key"},
        json={
            "records": [
                {
                    "feature_1": 0.5,
                    "feature_2": -0.5,
                    "category_id": 0,
                }
            ]
        },
    )

    assert response.status_code == 503


def test_trace_read_key_cannot_create_predictions(
    client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Geçerli okuma anahtarı tahmin oluşturma izni vermemeli."""
    test_client, _ = client
    monkeypatch.setenv("ML_TRACE_READ_KEY", "test-only-read-key")

    response = test_client.post(
        "/predict",
        headers={"X-Predict-Key": "test-only-read-key"},
        json={
            "records": [
                {
                    "feature_1": 0.5,
                    "feature_2": -0.5,
                    "category_id": 0,
                }
            ]
        },
    )

    assert response.status_code == 401

def test_prediction_rate_limit_returns_429(client) -> None:
    test_client, _ = client

    # Testte bekleme olmaması için sabit saat kullan.
    test_client.app.state.prediction_limiter = SlidingWindowLimiter(
        limit=2,
        window_seconds=60,
        clock=lambda: 0.0,
    )

    payload = {
        "records": [
            {
                "feature_1": 0.5,
                "feature_2": -0.5,
                "category_id": 0,
            }
        ]
    }
    headers = {"X-Predict-Key": "test-only-predict-key"}

    first = test_client.post("/predict", headers=headers, json=payload)
    second = test_client.post("/predict", headers=headers, json=payload)
    third = test_client.post("/predict", headers=headers, json=payload)

    assert first.status_code == 200
    assert second.status_code == 200
    assert third.status_code == 429
    assert third.headers["Retry-After"] == "60"
    assert "probabilities" not in third.json()

    # Tahmin kotası sağlık kontrolünü engellememeli.
    assert test_client.get("/health/ready").status_code == 200


def test_unauthorized_request_does_not_consume_prediction_quota(client) -> None:
    test_client, _ = client
    test_client.app.state.prediction_limiter = SlidingWindowLimiter(
        limit=1,
        window_seconds=60,
        clock=lambda: 0.0,
    )

    payload = {
        "records": [
            {
                "feature_1": 0.5,
                "feature_2": -0.5,
                "category_id": 0,
            }
        ]
    }

    unauthorized = test_client.post("/predict", json=payload)
    authorized = test_client.post(
        "/predict",
        headers={"X-Predict-Key": "test-only-predict-key"},
        json=payload,
    )

    assert unauthorized.status_code == 401
    assert authorized.status_code == 200