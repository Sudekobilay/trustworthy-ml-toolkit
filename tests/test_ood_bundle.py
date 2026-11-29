"""Modelle eşleştirilmiş OOD paketinin yüklenme testleri."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from core_engine.security.integrity import IntegrityError
from core_engine.security.ood_bundle import load_bound_ood
from tests.artifact_helpers import (
    prepare_bound_ood,
    write_manifest,
    write_ood_manifest,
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
