"""Model paketinin yüklenmesi ve bütünlük doğrulaması."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from core_engine.ml_engine.artifacts import load_artifacts, load_verified_artifacts
from core_engine.ml_engine.models import TabularMLP
from core_engine.security.integrity import IntegrityError
from tests.artifact_helpers import (
    update_report,
    write_manifest,
)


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
