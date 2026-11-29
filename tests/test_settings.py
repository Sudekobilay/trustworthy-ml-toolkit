"""Merkezi uygulama yapılandırmasının testleri."""

import pytest

from fastapi_boilerplate.app.settings import AppSettings


def base_environment() -> dict[str, str]:
    return {
        "ML_RUN_DIR": "artifacts/runs/example",
        "ML_TRACE_DB": "artifacts/traces/example.db",
    }


def test_default_limits() -> None:
    settings = AppSettings.from_env(base_environment())

    assert settings.prediction_limit == 60
    assert settings.prediction_window_seconds == 60.0
    assert settings.run_directory.is_absolute()
    assert settings.trace_database.is_absolute()


def test_custom_limits() -> None:
    environment = base_environment()
    environment["ML_PREDICTION_LIMIT"] = "12"
    environment["ML_PREDICTION_WINDOW_SECONDS"] = "30"

    settings = AppSettings.from_env(environment)

    assert settings.prediction_limit == 12
    assert settings.prediction_window_seconds == 30.0


@pytest.mark.parametrize("field", ["ML_RUN_DIR", "ML_TRACE_DB"])
def test_required_paths(field: str) -> None:
    environment = base_environment()
    del environment[field]

    with pytest.raises(ValueError, match=field):
        AppSettings.from_env(environment)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ML_PREDICTION_LIMIT", "0"),
        ("ML_PREDICTION_LIMIT", "1.5"),
        ("ML_PREDICTION_WINDOW_SECONDS", "-1"),
        ("ML_PREDICTION_WINDOW_SECONDS", "nan"),
        ("ML_PREDICTION_WINDOW_SECONDS", "inf"),
    ],
)
def test_invalid_limits(field: str, value: str) -> None:
    environment = base_environment()
    environment[field] = value

    with pytest.raises(ValueError, match=field):
        AppSettings.from_env(environment)



def test_identical_access_keys_are_rejected() -> None:
    """Tahmin ve okuma anahtarı aynıysa servis başlamamalı."""
    environment = {
        **base_environment(),
        "ML_PREDICT_KEY": "same-test-key",
        "ML_TRACE_READ_KEY": "same-test-key",
    }

    with pytest.raises(ValueError, match="farklı olmalıdır"):
        AppSettings.from_env(environment)


@pytest.mark.parametrize(
    "keys",
    [
        {"ML_PREDICT_KEY": "predict-test-key", "ML_TRACE_READ_KEY": "read-test-key"},
        {"ML_PREDICT_KEY": "predict-test-key"},
        {},
    ],
)
def test_different_or_missing_access_keys_are_accepted(
    keys: dict[str, str],
) -> None:
    """Farklı anahtarlar ya da tanımsız anahtar başlangıcı engellememeli."""
    AppSettings.from_env({**base_environment(), **keys})
