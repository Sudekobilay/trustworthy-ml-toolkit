from __future__ import annotations

import json
import sys
from pathlib import Path

from core_engine.data_pipeline.ingest import ingest_csv
from core_engine.data_pipeline.schema import DatasetSchema
from core_engine.ml_engine.schema_training import TrainingConfig, train_from_dataset
from tests.test_schema_training_api import ADULT_SCHEMA, _raw_adult_rows, download_adult

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))


def test_evaluation_report_for_schema_trained_run(tmp_path: Path) -> None:
    import build_evaluation_report

    raw = tmp_path / "raw" / "adult.data"
    raw.parent.mkdir()
    raw.write_text(_raw_adult_rows(1000, seed=5), encoding="utf-8")
    out = tmp_path / "download"
    assert download_adult.main(
        ["--out", str(out), "--raw", str(raw),
         "--sha256", download_adult.sha256_file(raw)]
    ) == 0
    dataset = tmp_path / "ingested"
    ingest_csv(out / "adult.csv", DatasetSchema.load(ADULT_SCHEMA), dataset)
    run = train_from_dataset(dataset, tmp_path / "runs",
                             TrainingConfig(epochs=1, batch_size=64))

    reports = tmp_path / "reports"
    build_evaluation_report.main(["--run-dir", str(run), "--out-root", str(reports)])
    report = json.loads(
        (reports / run.name / "evaluation_report.json").read_text(encoding="utf-8"))
    for split in ("validation", "test"):
        metrics = report["splits"][split]
        assert metrics["count"] > 0
        assert metrics["fairness"]["group"] in {"race", "sex"}
        assert set(metrics["slices"]["columns"]) >= {"race", "sex"}
