"""Degerlendirme raporu testleri."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from core_engine.ml_engine.evaluation_report import (
    REPORT_NAME,
    load_report,
    split_metrics,
    write_report,
)
from core_engine.security.integrity import IntegrityError


def _data() -> tuple[list[float], list[int], list[int]]:
    probabilities, targets, groups = [], [], []
    for index in range(200):
        target = index % 2
        probabilities.append(0.8 if target else 0.2)
        targets.append(target)
        groups.append(index % 4)
    # Birkac yanlis tahmin: metrikler mukemmel olmasin.
    probabilities[0], probabilities[1] = 0.9, 0.1
    return probabilities, targets, groups


def _run(tmp_path: Path, text: str = '{"run": "a"}') -> Path:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    (run / "integrity_manifest.json").write_text(text, encoding="utf-8")
    return run


def _sha(run: Path) -> str:
    return hashlib.sha256((run / "integrity_manifest.json").read_bytes()).hexdigest()


def test_split_metrics_values() -> None:
    metrics = split_metrics(*_data())
    assert metrics["count"] == 200
    assert metrics["positive_rate"] == pytest.approx(0.5)
    assert 0.9 < metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["brier"] <= 1.0
    assert 0.0 <= metrics["ece"] <= 1.0
    assert metrics["fairness"]["group"] == "category"
    assert set(metrics["fairness"]["selection_rates"]) == {"0", "1", "2", "3"}
    assert len(metrics["abstention"]) == 9
    assert metrics["abstention"][0]["coverage"] == pytest.approx(1.0)


def test_split_metrics_rejects_length_mismatch() -> None:
    probabilities, targets, groups = _data()
    with pytest.raises(ValueError):
        split_metrics(probabilities, targets[:-1], groups)


def test_write_and_load_roundtrip(tmp_path: Path) -> None:
    run = _run(tmp_path)
    out = tmp_path / "reports"
    write_report(out, _sha(run), {"test": split_metrics(*_data())})
    payload = load_report(out, run)
    assert payload["model_sha256"] == _sha(run)
    assert payload["splits"]["test"]["count"] == 200
    json.loads((out / REPORT_NAME).read_text(encoding="utf-8"))


def test_existing_report_is_not_overwritten(tmp_path: Path) -> None:
    run = _run(tmp_path)
    out = tmp_path / "reports"
    write_report(out, _sha(run), {"test": split_metrics(*_data())})
    with pytest.raises(FileExistsError):
        write_report(out, _sha(run), {"test": split_metrics(*_data())})


def test_report_for_other_model_is_rejected(tmp_path: Path) -> None:
    run = _run(tmp_path)
    out = tmp_path / "reports"
    write_report(out, _sha(run), {"test": split_metrics(*_data())})
    _run(tmp_path, '{"run": "b"}')
    with pytest.raises(IntegrityError, match="ait degil"):
        load_report(out, run)