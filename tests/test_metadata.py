"""Ortak bilgi sözleşmesinin testleri."""

import json
from pathlib import Path

import pytest

from core_engine.ml_engine.metadata import (
    compatibility_problems,
    read_artifact_metadata,
)

SPLIT = {"train_ratio": 0.7, "validation_ratio": 0.15, "test_ratio": 0.15, "seed": 42}
SOURCE = "a" * 64
FEATURES = ["feature_1", "feature_2"]


def _write(directory: Path, name: str, record: dict) -> Path:
    directory.mkdir()
    (directory / name).write_text(json.dumps(record), encoding="utf-8")
    return directory


def _model_run(tmp_path: Path, **changes) -> Path:
    record = {
        "format_version": 1,
        "feature_names": FEATURES,
        "split_config": SPLIT,
        "preprocessing_provenance": {"source": {"sha256": SOURCE}},
        "test_evaluated": False,
        **changes,
    }
    return _write(tmp_path / "tabular_run", "report.json", record)


def _ood(tmp_path: Path, **changes) -> Path:
    record = {
        "format_version": 1,
        "feature_names": FEATURES,
        "split_config": SPLIT,
        "source_sha256": SOURCE,
        "test_evaluated": False,
        **changes,
    }
    return _write(tmp_path / "bound_ood", "policy.json", record)


def _comparison(tmp_path: Path) -> Path:
    record = {
        "format_version": 1,
        "feature_names": FEATURES,
        "split_config": SPLIT,
        "source_mlp_run": "C:\\runs\\tabular_run",
        "test_evaluated": False,
    }
    return _write(tmp_path / "binary_cmp", "comparison.json", record)


def test_three_kinds_are_read_into_common_shape(tmp_path: Path) -> None:
    run = read_artifact_metadata(_model_run(tmp_path))
    ood = read_artifact_metadata(_ood(tmp_path))
    comparison = read_artifact_metadata(_comparison(tmp_path))

    assert (run.kind, ood.kind, comparison.kind) == (
        "model_run",
        "ood_bundle",
        "comparison",
    )
    assert run.source_sha256 == ood.source_sha256 == SOURCE
    assert comparison.source_sha256 is None
    assert run.feature_names == ("feature_1", "feature_2")
    assert run.artifact_id == "tabular_run"


def test_reading_does_not_modify_files(tmp_path: Path) -> None:
    directory = _model_run(tmp_path)
    before = (directory / "report.json").read_bytes()

    read_artifact_metadata(directory)

    assert (directory / "report.json").read_bytes() == before


def test_matching_artifacts_are_compatible(tmp_path: Path) -> None:
    run = read_artifact_metadata(_model_run(tmp_path))
    ood = read_artifact_metadata(_ood(tmp_path))
    comparison = read_artifact_metadata(_comparison(tmp_path))

    assert compatibility_problems(run, ood) == []
    # Karşılaştırmada veri özeti yok; diğer alanlar yeterli.
    assert compatibility_problems(run, comparison) == []


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"feature_names": ["feature_2", "feature_1"]}, "Özellik"),
        ({"split_config": {**SPLIT, "seed": 7}}, "split_config"),
        ({"source_sha256": "b" * 64}, "source_sha256"),
    ],
)
def test_differences_are_reported(
    tmp_path: Path, changes: dict, message: str
) -> None:
    run = read_artifact_metadata(_model_run(tmp_path))
    ood = read_artifact_metadata(_ood(tmp_path, **changes))

    problems = compatibility_problems(run, ood)

    assert len(problems) == 1
    assert message in problems[0]


@pytest.mark.parametrize(
    "changes",
    [
        {"format_version": 0},
        {"feature_names": []},
        {"feature_names": ["a", "a"]},
        {"split_config": {"seed": 42}},
        {"test_evaluated": "no"},
    ],
)
def test_invalid_records_are_rejected(tmp_path: Path, changes: dict) -> None:
    with pytest.raises(ValueError):
        read_artifact_metadata(_model_run(tmp_path, **changes))


def test_directory_must_hold_exactly_one_record(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="tam olarak bir"):
        read_artifact_metadata(empty)

    both = _model_run(tmp_path)
    (both / "policy.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="tam olarak bir"):
        read_artifact_metadata(both)
