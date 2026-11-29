"""Model artifact'lerinin yüklenmesi ve geçersiz çıktıların reddedilmesi."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.features.standardization import StreamingStandardizer
from core_engine.ml_engine.artifacts import load_artifacts, load_verified_artifacts
from core_engine.ml_engine.models import TabularMLP
from core_engine.ml_engine.prediction import TabularPredictor
from core_engine.security.integrity import IntegrityError, build_manifest
from core_engine.security.ood import MahalanobisDetector
from core_engine.security.ood_bundle import load_bound_ood
from core_engine.tracing.store import PredictionTraceStore
from fastapi_boilerplate.app.main import create_app


@pytest.fixture
def saved_run(tmp_path: Path) -> Path:
    """Gerçek deneyden bağımsız, küçük bir model paketi oluştur."""
    torch.manual_seed(42)

    config = {
        "numerical_features": 2,
        "categorical_cardinalities": [4],
        "embedding_dims": [3],
        "hidden_dims": [8],
    }

    model = TabularMLP(**config)
    torch.save(model.state_dict(), tmp_path / "model_state.pt")

    scaler = StreamingStandardizer().fit(
        [np.array([[1.0, 2.0], [3.0, 4.0]])]
    )
    scaler.save(
        tmp_path / "preprocessing.json",
        feature_names=["feature_1", "feature_2"],
    )

    report = {
        "format_version": 1,
        "status": "completed",
        "model_type": "TabularMLP",
        "model_config": config,
        "feature_names": ["feature_1", "feature_2"],
        "artifacts": {
            "weights": "model_state.pt",
            "preprocessing": "preprocessing.json",
        },
    }

    (tmp_path / "report.json").write_text(
        json.dumps(report),
        encoding="utf-8",
    )

    return tmp_path


def update_report(directory: Path, field: str, value: object) -> None:
    """Bir rapor alanını test senaryosu için değiştir."""
    path = directory / "report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report[field] = value
    path.write_text(json.dumps(report), encoding="utf-8")


def test_loading_restores_predictions(saved_run: Path) -> None:
    """Kaydedilmiş ağırlıklar aynı model çıktısını geri üretmeli."""
    loaded = load_artifacts(saved_run)

    reference = TabularMLP(**loaded.report["model_config"])
    reference.load_state_dict(
        torch.load(
            saved_run / "model_state.pt",
            map_location="cpu",
            weights_only=True,
        )
    )
    reference.eval()

    numerical = torch.tensor([[0.2, -0.4], [0.5, 0.8]])
    categorical = torch.tensor([[0], [3]])

    with torch.inference_mode():
        expected = reference(numerical, categorical)
        actual = loaded.model(numerical, categorical)

    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    assert not loaded.model.training
    assert loaded.scaler.n_samples_seen_ == 2


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("format_version", 99),
        ("status", "running"),
        ("model_type", "UnknownModel"),
    ],
)
def test_unsupported_report_is_rejected(
    saved_run: Path,
    field: str,
    value: object,
) -> None:
    update_report(saved_run, field, value)

    with pytest.raises(ValueError):
        load_artifacts(saved_run)


def test_missing_weights_are_rejected(saved_run: Path) -> None:
    (saved_run / "model_state.pt").unlink()

    with pytest.raises(FileNotFoundError):
        load_artifacts(saved_run)


def test_reversed_feature_order_is_rejected(saved_run: Path) -> None:
    update_report(
        saved_run,
        "feature_names",
        ["feature_2", "feature_1"],
    )

    with pytest.raises(ValueError, match="sütun sırası"):
        load_artifacts(saved_run)


def test_path_outside_run_directory_is_rejected(saved_run: Path) -> None:
    update_report(
        saved_run,
        "artifacts",
        {
            "weights": "../outside.pt",
            "preprocessing": "preprocessing.json",
        },
    )

    with pytest.raises(ValueError, match="deney klasöründe"):
        load_artifacts(saved_run)


def test_incompatible_weights_are_rejected(saved_run: Path) -> None:
    different_model = TabularMLP(
        numerical_features=2,
        categorical_cardinalities=[4],
        embedding_dims=[3],
        hidden_dims=[16],
    )
    torch.save(
        different_model.state_dict(),
        saved_run / "model_state.pt",
    )

    with pytest.raises(RuntimeError):
        load_artifacts(saved_run)


def test_nonfinite_weights_are_rejected(saved_run: Path) -> None:
    path = saved_run / "model_state.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)

    first_key = next(iter(state))
    state[first_key] = torch.full_like(state[first_key], float("nan"))
    torch.save(state, path)

    with pytest.raises(ValueError, match="ağırlıklarında"):
        load_artifacts(saved_run)

def write_manifest(directory: Path) -> None:
    """Test dosyalarının mevcut durumunu referans al."""
    manifest = build_manifest(
        directory,
        ["model_state.pt", "preprocessing.json", "report.json"],
    )
    (directory / "integrity_manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )


def test_verified_loading_accepts_matching_files(saved_run: Path) -> None:
    write_manifest(saved_run)

    loaded = load_verified_artifacts(saved_run)

    assert not loaded.model.training
    assert loaded.scaler.n_samples_seen_ == 2


def test_verified_loading_requires_manifest(saved_run: Path) -> None:
    with pytest.raises(IntegrityError, match="manifesti gerekli"):
        load_verified_artifacts(saved_run)


@pytest.mark.parametrize(
    "filename",
    ["model_state.pt", "preprocessing.json", "report.json"],
)
def test_changed_file_is_rejected_before_weight_loading(
    saved_run: Path,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
) -> None:
    write_manifest(saved_run)

    path = saved_run / filename
    with path.open("ab") as handle:
        handle.write(b"\nchanged")

    def forbidden_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("Ağırlık yükleme çağrılmamalıydı.")

    monkeypatch.setattr(torch, "load", forbidden_load)

    with pytest.raises(IntegrityError, match="eşleşmiyor"):
        load_verified_artifacts(saved_run)


def test_report_cannot_redirect_to_unchecked_weights(saved_run: Path) -> None:
    update_report(
        saved_run,
        "artifacts",
        {
            "weights": "other_weights.pt",
            "preprocessing": "preprocessing.json",
        },
    )
    write_manifest(saved_run)

    with pytest.raises(IntegrityError, match="kontrol edilen"):
        load_verified_artifacts(saved_run)

def test_predictor_matches_manual_preprocessing(saved_run: Path) -> None:
    """Birleşik tahmin, elle yapılan aynı akışla eşleşmeli."""
    write_manifest(saved_run)

    predictor = TabularPredictor(saved_run)
    artifacts = load_verified_artifacts(saved_run)

    numerical = np.array([[2.0, 3.0], [4.0, 5.0]], dtype=np.float32)
    categorical = np.array([[0], [3]], dtype=np.int64)

    actual = predictor.predict_proba(
        numerical,
        categorical,
        feature_names=["feature_1", "feature_2"],
    )

    with torch.inference_mode():
        expected = torch.sigmoid(
            artifacts.model(
                torch.from_numpy(artifacts.scaler.transform(numerical)),
                torch.from_numpy(categorical),
            )
        ).numpy()

    np.testing.assert_array_equal(actual, expected)
    assert actual.shape == (2,)
    assert ((actual >= 0) & (actual <= 1)).all()


def test_predictor_rejects_wrong_feature_order(saved_run: Path) -> None:
    write_manifest(saved_run)
    predictor = TabularPredictor(saved_run)

    with pytest.raises(ValueError, match="sırası"):
        predictor.predict_proba(
            np.array([[1.0, 2.0]]),
            np.array([[0]], dtype=np.int64),
            feature_names=["feature_2", "feature_1"],
        )


def test_predictor_does_not_truncate_float_categories(saved_run: Path) -> None:
    """1.9 gibi bir kategori sessizce 1'e dönüştürülmemeli."""
    write_manifest(saved_run)
    predictor = TabularPredictor(saved_run)

    with pytest.raises(TypeError, match="tam sayı"):
        predictor.predict_proba(
            np.array([[1.0, 2.0]]),
            np.array([[1.9]]),
            feature_names=["feature_1", "feature_2"],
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
    assert response.json() == expected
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

def prepare_bound_ood(saved_run: Path) -> Path:
    """Küçük model fixture'ı için modelle eşleşen OOD paketi oluştur."""
    split_config = asdict(SplitConfig())
    source_hash = "a" * 64

    update_report(saved_run, "split_config", split_config)
    update_report(
        saved_run,
        "preprocessing_provenance",
        {
            "source": {"sha256": source_hash},
            "split_config": split_config,
            "training_samples": 4,
        },
    )
    write_manifest(saved_run)

    directory = saved_run / "ood"
    directory.mkdir()

    detector = MahalanobisDetector().fit(
        [
            np.array(
                [
                    [-1.0, -1.0],
                    [-1.0, 1.0],
                    [1.0, -1.0],
                    [1.0, 1.0],
                ]
            )
        ]
    )
    detector.save(directory / "detector.json")

    model_manifest = build_manifest(
        saved_run,
        ["model_state.pt", "preprocessing.json", "report.json"],
    )

    policy = {
        "format_version": 1,
        "feature_names": ["feature_1", "feature_2"],
        "input_space": "raw_numerical",
        "score_type": "squared_mahalanobis",
        "comparison": "strictly_greater",
        "split_algorithm": "record-split-v1",
        "split_config": split_config,
        "source_sha256": source_hash,
        "training_samples": 4,
        "model_binding": {
            "artifact_id": saved_run.name,
            "files": model_manifest["files"],
        },
        "threshold_policy": {
            "threshold": 9.0,
            "target_tail_fraction": 0.01,
            "calibration_samples": 100,
        },
    }
    (directory / "policy.json").write_text(
        json.dumps(policy),
        encoding="utf-8",
    )
    write_ood_manifest(directory)
    return directory


def write_ood_manifest(directory: Path) -> None:
    manifest = build_manifest(
        directory,
        ["detector.json", "policy.json"],
    )
    (directory / "integrity_manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )


def test_bound_ood_loads_and_flags_far_input(saved_run: Path) -> None:
    directory = prepare_bound_ood(saved_run)
    loaded = load_bound_ood(directory, saved_run)

    scores = loaded.detector.score_samples(
        np.array([[0.0, 0.0], [8.0, 8.0]])
    )

    np.testing.assert_array_equal(
        loaded.policy.flag(scores),
        [False, True],
    )
    assert loaded.feature_names == ("feature_1", "feature_2")


def test_bound_ood_rejects_modified_detector(saved_run: Path) -> None:
    directory = prepare_bound_ood(saved_run)

    with (directory / "detector.json").open("ab") as handle:
        handle.write(b"\nchanged")

    with pytest.raises(IntegrityError):
        load_bound_ood(directory, saved_run)


def test_bound_ood_rejects_changed_model_even_with_new_manifest(
    saved_run: Path,
) -> None:
    directory = prepare_bound_ood(saved_run)

    with (saved_run / "model_state.pt").open("ab") as handle:
        handle.write(b"\nchanged")

    # Modelin kendi manifesti güncellense bile OOD'nin eski bağlantısı
    # yeni model dosyasını kabul etmemeli.
    write_manifest(saved_run)

    with pytest.raises(IntegrityError):
        load_bound_ood(directory, saved_run)


def test_bound_ood_rejects_negative_threshold(saved_run: Path) -> None:
    directory = prepare_bound_ood(saved_run)
    path = directory / "policy.json"
    policy = json.loads(path.read_text(encoding="utf-8"))
    policy["threshold_policy"]["threshold"] = -1
    path.write_text(json.dumps(policy), encoding="utf-8")
    write_ood_manifest(directory)

    with pytest.raises(ValueError, match="Eşik sonlu"):
        load_bound_ood(directory, saved_run)


def test_bound_ood_rejects_reversed_features(saved_run: Path) -> None:
    directory = prepare_bound_ood(saved_run)
    path = directory / "policy.json"
    policy = json.loads(path.read_text(encoding="utf-8"))
    policy["feature_names"] = ["feature_2", "feature_1"]
    path.write_text(json.dumps(policy), encoding="utf-8")
    write_ood_manifest(directory)

    with pytest.raises(ValueError, match="özellik sırası"):
        load_bound_ood(directory, saved_run)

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
