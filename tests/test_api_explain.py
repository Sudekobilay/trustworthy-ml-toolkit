"""Gerçek küçük model paketiyle /explain uç noktası testleri."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core_engine.security.integrity import IntegrityError
from fastapi_boilerplate.app.main import create_app
from tests.artifact_helpers import (
    prepare_bound_background,
    prepare_bound_ood,
    write_manifest,
)

HEADERS = {"X-Predict-Key": "test-only-predict-key"}
NEAR = {"feature_1": 0.0, "feature_2": 0.0, "category_id": 0}
FAR = {"feature_1": 8.0, "feature_2": 8.0, "category_id": 3}


def test_explanations_add_up_and_carry_ood_flags(
    saved_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ood_directory = prepare_bound_ood(saved_run)
    background_directory = prepare_bound_background(saved_run)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    monkeypatch.setenv("ML_OOD_DIR", str(ood_directory))
    monkeypatch.setenv("ML_EXPLAIN_DIR", str(background_directory))

    with TestClient(create_app()) as client:
        response = client.post("/explain", headers=HEADERS, json={"records": [NEAR, FAR]})
        predicted = client.post("/predict", headers=HEADERS, json={"records": [NEAR, FAR]})

    assert response.status_code == 200
    result = response.json()

    assert result["method"] == "exact_shapley_interventional"
    assert len(result["background_sha256"]) == 64
    assert [item["ood_flagged"] for item in result["explanations"]] == [False, True]
    assert "güvenilir değildir" in result["warning"]

    for item, probability in zip(
        result["explanations"], predicted.json()["probabilities"], strict=True
    ):
        assert set(item["contributions"]) == {"feature_1", "feature_2", "category_id"}
        # Verimlilik: katkılar toplamı = tahmin - ortalama tahmin.
        assert sum(item["contributions"].values()) == pytest.approx(
            item["prediction"] - result["base_value"], abs=1e-6
        )
        # Açıklanan tahmin /predict ile aynı olmalı.
        assert item["prediction"] == pytest.approx(probability, abs=1e-6)


def test_without_ood_flags_are_none_and_no_warning(
    saved_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    monkeypatch.setenv("ML_EXPLAIN_DIR", str(prepare_bound_background(saved_run)))

    with TestClient(create_app()) as client:
        response = client.post("/explain", headers=HEADERS, json={"records": [NEAR]})

    assert response.status_code == 200
    assert response.json()["explanations"][0]["ood_flagged"] is None
    assert response.json()["warning"] is None


def test_unconfigured_explain_returns_503(
    saved_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(saved_run)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))

    with TestClient(create_app()) as client:
        response = client.post("/explain", headers=HEADERS, json={"records": [NEAR]})

    assert response.status_code == 503
    assert "arka plan" in response.json()["detail"]


def test_explain_requires_key_and_limits_records(
    saved_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    monkeypatch.setenv("ML_EXPLAIN_DIR", str(prepare_bound_background(saved_run)))

    with TestClient(create_app()) as client:
        unauthorized = client.post("/explain", json={"records": [NEAR]})
        too_many = client.post("/explain", headers=HEADERS, json={"records": [NEAR] * 9})

    assert unauthorized.status_code == 401
    assert too_many.status_code == 422


def test_tampered_background_prevents_startup(
    saved_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = prepare_bound_background(saved_run)
    (directory / "background.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    monkeypatch.setenv("ML_EXPLAIN_DIR", str(directory))

    with pytest.raises(IntegrityError):
        with TestClient(create_app()):
            pass
