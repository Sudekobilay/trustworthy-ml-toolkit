"""Benchmark runner and report on a tiny dataset (heavy sizes run manually)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from benchmarks import report, run, steps

HEAVY = os.environ.get("RUN_HEAVY_BENCHMARKS") == "1"


def test_runner_and_report_small(tmp_path: Path) -> None:
    path = run.run([1000], tmp_path, seed=0, repeats=1,
                   steps=["ingest", "validate", "lineage_verify", "read_pandas"])
    results = json.loads(path.read_text(encoding="utf-8"))
    assert results["environment"]["python"]
    size = results["sizes"][0]
    assert size["rows"] == 1000
    ingest = size["steps"]["ingest"]
    assert ingest["rows_out"] == 1000 and ingest["wall_s"] > 0
    assert ingest["input_bytes"] > 0 and ingest["output_bytes"] > 0
    assert size["steps"]["lineage_verify"]["rows_out"] == 1000
    # a second run never overwrites the first
    second = run.run([1000], tmp_path, seed=0, repeats=1, steps=["validate"])
    assert second != path and path.exists()
    text = report.render(results)
    assert "| 1,000 | ingest |" in text


def test_generate_csv_is_reproducible(tmp_path: Path) -> None:
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    steps.generate_csv(a, 50, seed=1, chunk=7)
    steps.generate_csv(b, 50, seed=1, chunk=7)
    assert a.read_bytes() == b.read_bytes()
    assert len(a.read_text().splitlines()) == 51


def test_peak_rss_reports_method() -> None:
    value, method = steps.peak_rss_bytes()
    assert method in {"resource.getrusage", "psutil", "unavailable"}
    assert value is None or value > 0


def test_report_handles_missing_values() -> None:
    text = report.render({"sizes": [{"rows": 5, "steps": {"x": {"wall_s": None}}}]})
    assert "| 5 | x | n/a |" in text


@pytest.mark.skipif(not HEAVY, reason="set RUN_HEAVY_BENCHMARKS=1")
def test_heavy_benchmark(tmp_path: Path) -> None:
    path = run.run([1_000_000], tmp_path, repeats=1)
    assert path.exists()
