"""Gerçek model paketiyle çalışan API testleri (kayıt ve OOD dahil)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from core_engine.ml_engine.prediction import TabularPredictor
from core_engine.security.integrity import IntegrityError
from core_engine.tracing.store import PredictionTraceStore
from fastapi_boilerplate.app.main import create_app
from tests.artifact_helpers import (
    prepare_bound_ood,
    write_manifest,
)


def test_api_matches_real_predictor(
    saved_run: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HTTP yanıtı, gerçek PyTorch tahmin bileşeniyle eşleşmeli."""
    write_manifest(saved_run)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))

    numerical = np.array(
        [[0.5, -0.5], [-1.0, 1.0]],
        dtype=np.float64,
    )
    categorical = np.array([[0], [1]], dtype=np.int64)

    expected = TabularPredictor(saved_run).predict_proba(
        numerical,
        categorical,
        feature_names=["feature_1", "feature_2"],
    )

    payload = {
        "records": [
            {
                "feature_1": 0.5,
                "feature_2": -0.5,
                "category_id": 0,
            },
            {
                "feature_1": -1.0,
                "feature_2": 1.0,
                "category_id": 1,
            },
        ]
    }

    with TestClient(create_app()) as client:
        assert client.get("/health/ready").status_code == 200

        first = client.post(
            "/predict",
            headers={"X-Predict-Key": "test-only-predict-key"},
            json=payload,
        )
        second = client.post(
            "/predict",
            headers={"X-Predict-Key": "test-only-predict-key"},
            json=payload,
        )

    assert first.status_code == 200
    assert second.status_code == 200

    result = first.json()

    np.testing.assert_allclose(
        result["probabilities"],
        expected,
        rtol=0.0,
        atol=1e-7,
    )
    assert result["artifact_id"] == saved_run.name
    assert result["calibrated"] is False

    # Aynı girdide tahmin aynı; her isteğin takip kimliği farklı.
    assert second.json()["probabilities"] == result["probabilities"]
    assert second.json()["request_id"] != result["request_id"]


@pytest.mark.parametrize(
    "filename",
    ["model_state.pt", "preprocessing.json", "report.json"],
)
def test_api_rejects_changed_artifacts_at_startup(
    saved_run: Path,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
) -> None:
    """Dosya değişmişse servis modelle hazır duruma geçmemeli."""
    write_manifest(saved_run)

    with (saved_run / filename).open("ab") as handle:
        handle.write(b"\nchanged")

    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))

    with pytest.raises(IntegrityError, match="eşleşmiyor"):
        with TestClient(create_app()):
            pass

def test_api_exposes_loaded_model_metadata(
    saved_run: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Model bilgileri gerçekten yüklenen test modeline ait olmalı."""
    write_manifest(saved_run)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))

    reference = TabularPredictor(saved_run)

    with TestClient(create_app()) as client:
        response = client.get("/model/info")

    assert response.status_code == 200

    expected = {
        "artifact_id": saved_run.name,
        **reference.describe(),
    }
    body = response.json()
    # Additive feature flags; nothing optional is configured here.
    assert body.pop("capabilities") == {
        "explain_available": False,
        "what_if_available": True,
        "calibration": False,
        "ood": False,
        "imputation": False,
        "evaluation_report": False,
        "drift_reference": False,
        "registry": False,
    }
    assert body == expected
    assert response.json()["numerical_features"] == [
        "feature_1",
        "feature_2",
    ]
    assert response.json()["calibrated"] is False

def test_api_response_is_persisted(
    saved_run: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """API kapanınca da başarılı yanıtın kaydı okunabilmeli."""
    write_manifest(saved_run)
    database_path = tmp_path / "api_predictions.db"

    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    monkeypatch.setenv("ML_TRACE_DB", str(database_path))

    with TestClient(create_app()) as client:
        response = client.post(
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

    store = PredictionTraceStore(database_path)
    try:
        trace = store.get(result["request_id"])
        assert trace is not None
        assert trace["artifact_id"] == result["artifact_id"]
        assert trace["probabilities"] == result["probabilities"]
        assert trace["calibrated"] == result["calibrated"]
        # OOD yapılandırılmadığında OOD kaydı oluşmamalı.
        assert trace["ood"] is None
    finally:
        store.close()


def test_api_returns_503_when_trace_cannot_be_saved(
    saved_run: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kayıt başarısızsa başarılı tahmin yanıtı verilmemeli."""
    write_manifest(saved_run)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))

    def failed_save(self, *args, **kwargs) -> None:
        raise SQLAlchemyError("Simulated database failure")

    monkeypatch.setattr(PredictionTraceStore, "save", failed_save)

    with TestClient(create_app()) as client:
        response = client.post(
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
    assert "kaydedilemedi" in response.json()["detail"]
    assert "Simulated" not in response.text


def test_api_returns_ood_warnings_without_blocking_prediction(
    saved_run: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uzak girdi uyarı almalı; uyarı modunda tahmin yine dönmeli."""
    ood_directory = prepare_bound_ood(saved_run)

    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    monkeypatch.setenv("ML_OOD_DIR", str(ood_directory))
    monkeypatch.setenv("ML_TRACE_READ_KEY", "test-only-trace-read-key")

    with TestClient(create_app()) as client:
        response = client.post(
            "/predict",
            headers={"X-Predict-Key": "test-only-predict-key"},
            json={
                "records": [
                    {
                        "feature_1": 0.0,
                        "feature_2": 0.0,
                        "category_id": 0,
                    },
                    {
                        "feature_1": 8.0,
                        "feature_2": 8.0,
                        "category_id": 0,
                    },
                ]
            },
        )

    assert response.status_code == 200
    result = response.json()

    assert len(result["probabilities"]) == 2
    assert result["ood"]["mode"] == "warn"
    assert result["ood"]["flagged"] == [False, True]
    # OOD işaretli kayıt, olasılığından bağımsız olarak insana yönlendirilir.
    assert result["trust"]["statuses"][1] == "human_review"
    assert result["ood"]["scores"][1] > result["ood"]["threshold"]
    assert result["ood"]["scores"][0] <= result["ood"]["threshold"]
    # Yanıt, kullanılan OOD paketinin manifest özetini taşımalı.
    expected_bundle = hashlib.sha256(
        (ood_directory / "integrity_manifest.json").read_bytes()
    ).hexdigest()
    assert result["ood"]["bundle_sha256"] == expected_bundle

    # Uygulama yeniden başlasa da kaydedilen OOD sonucu GET ile aynen okunmalı.
    with TestClient(create_app()) as client:
        trace_response = client.get(
            f"/predictions/{result['request_id']}",
            headers={"X-Trace-Read-Key": "test-only-trace-read-key"},
        )

    assert trace_response.status_code == 200
    assert trace_response.json()["ood"] == result["ood"]
