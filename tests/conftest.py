"""Testlerin yerel uygulama verilerinden ayrılması."""

from pathlib import Path

import pytest

from tests.artifact_helpers import build_saved_run


@pytest.fixture(autouse=True)
def isolated_trace_database(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Her test kendi geçici kayıt veritabanını kullansın."""
    monkeypatch.setenv(
        "ML_TRACE_DB",
        str(tmp_path / "test_predictions.db"),
    )
@pytest.fixture(autouse=True)
def configured_prediction_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Testlerde kullanılan, gerçek erişim sağlamayan örnek anahtar."""
    monkeypatch.setenv("ML_PREDICT_KEY", "test-only-predict-key")

@pytest.fixture(autouse=True)
def default_rate_limit_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Testlerin başlangıç kotasını sabit tut."""
    monkeypatch.setenv("ML_PREDICTION_LIMIT", "60")
    monkeypatch.setenv("ML_PREDICTION_WINDOW_SECONDS", "60")

@pytest.fixture(autouse=True)
def isolated_ood_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OOD gerektiren testler kendi paketini açıkça tanımlasın."""
    monkeypatch.delenv("ML_OOD_DIR", raising=False)
    monkeypatch.delenv("ML_EXPLAIN_DIR", raising=False)
    monkeypatch.delenv("ML_RUN_DIR", raising=False)
    monkeypatch.delenv("ML_TRACE_READ_KEY", raising=False)
    monkeypatch.delenv("ML_CALIBRATION_DIR", raising=False)
    monkeypatch.delenv("ML_REPORT_DIR", raising=False)
    monkeypatch.delenv("ML_REGISTRY_PATH", raising=False)
    monkeypatch.delenv("ML_DRIFT_REFERENCE_DIR", raising=False)
    monkeypatch.delenv("ML_LOG_LEVEL", raising=False)
    monkeypatch.delenv("ML_FEEDBACK_KEY", raising=False)
    monkeypatch.delenv("ML_STORE_INPUTS", raising=False)
    monkeypatch.delenv("ML_INPUT_RETENTION_DAYS", raising=False)
    monkeypatch.delenv("ML_CORS_ORIGINS", raising=False)
    monkeypatch.delenv("ML_RUNS_ROOT", raising=False)
    monkeypatch.delenv("ML_IMPUTATION_MAX_RELIABLE", raising=False)


@pytest.fixture
def saved_run(tmp_path: Path) -> Path:
    """Gerçek deneyden bağımsız, küçük bir model paketi oluştur."""
    return build_saved_run(tmp_path)
