"""Açıklama arka planı paketinin doğrulanarak yüklenmesi."""

import json
from pathlib import Path

import pytest

from core_engine.ml_engine.explain_bundle import load_bound_background
from core_engine.security.integrity import IntegrityError
from tests.artifact_helpers import (
    prepare_bound_background,
    write_background_manifest,
    write_manifest,
)


def _edit(directory: Path, **changes) -> None:
    path = directory / "background.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record.update(changes)
    path.write_text(json.dumps(record), encoding="utf-8")
    write_background_manifest(directory)


def test_bound_background_loads(saved_run: Path) -> None:
    loaded = load_bound_background(prepare_bound_background(saved_run), saved_run)

    assert loaded.numerical.shape == (3, 2)
    assert loaded.categories.tolist() == [0, 1, 2]
    assert loaded.feature_names == ("feature_1", "feature_2")
    assert len(loaded.bundle_sha256) == 64


def test_modified_background_is_rejected(saved_run: Path) -> None:
    directory = prepare_bound_background(saved_run)
    (directory / "background.json").write_text("{}", encoding="utf-8")

    with pytest.raises(IntegrityError):
        load_bound_background(directory, saved_run)


def test_changed_model_is_rejected(saved_run: Path) -> None:
    directory = prepare_bound_background(saved_run)
    (saved_run / "report.json").write_text(
        (saved_run / "report.json").read_text(encoding="utf-8") + " ",
        encoding="utf-8",
    )
    write_manifest(saved_run)

    with pytest.raises(IntegrityError):
        load_bound_background(directory, saved_run)


@pytest.mark.parametrize(
    "changes",
    [
        {"selection": {"split": "test", "seed": 0, "size": 3}},
        {"feature_names": ["feature_2", "feature_1"]},
        {"categories": [0, 1]},
        {"categories": [0.5, 1, 2]},
        {"numerical": [[1.0], [2.0], [3.0]]},
        {"test_evaluated": True},
    ],
)
def test_invalid_background_is_rejected(saved_run: Path, changes: dict) -> None:
    directory = prepare_bound_background(saved_run)
    _edit(directory, **changes)

    with pytest.raises(ValueError):
        load_bound_background(directory, saved_run)
