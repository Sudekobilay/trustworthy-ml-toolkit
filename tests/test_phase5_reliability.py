"""Phase 5: calibration/OOD comparison, fairness mitigation, group split.
Everything runs in tmp dirs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from core_engine.data_pipeline.group_splitting import (
    GroupSplitter,
    check_group_leakage,
    group_leakage,
)
from core_engine.data_pipeline.parquet_builder import BuilderConfig, build_parquet
from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.ml_engine.calibration import _sigmoid
from core_engine.ml_engine.calibration_methods import (
    METHODS,
    compare_calibration_methods,
    log_loss,
)
from core_engine.ml_engine.fairness_mitigation import (
    apply_group_thresholds,
    fit_group_thresholds,
    mitigate_with_group_thresholds,
)
from core_engine.security.integrity import sha256_file
from core_engine.security.ood_methods import (
    KNNDistanceDetector,
    compare_ood_methods,
)
from tests.artifact_helpers import build_saved_run, write_manifest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))
TOL = 1e-6


# 1. Calibration comparison ----------------------------------------------------
def _overconfident(n: int, seed: int):
    rng = np.random.default_rng(seed)
    true_logit = rng.normal(scale=1.5, size=n)
    y = (rng.random(n) < _sigmoid(true_logit)).astype(np.int64)
    return 3.0 * true_logit, y  # model logits are 3x too confident


def test_calibration_methods_improve_overconfident_model() -> None:
    vl, vy = _overconfident(3000, 0)
    tl, ty = _overconfident(3000, 1)
    result = compare_calibration_methods(vl, vy, tl, ty)
    methods = result["methods"]
    assert set(methods) == set(METHODS)
    raw = methods["uncalibrated"]["test"]
    for name in ("temperature_scaling", "platt", "isotonic"):
        assert methods[name]["test"]["ece"] < raw["ece"]
        assert methods[name]["test"]["log_loss"] < raw["log_loss"]
    assert methods["temperature_scaling"]["params"]["temperature"] == pytest.approx(
        3.0, rel=0.15)
    assert methods["platt"]["params"]["slope"] == pytest.approx(1 / 3, rel=0.15)
    assert result["best_test_ece"] in METHODS
    json.dumps(result, allow_nan=False)


def test_calibration_rejects_single_class_and_log_loss_clips() -> None:
    with pytest.raises(ValueError):
        compare_calibration_methods([0.1, 0.2], [1, 1], [0.1], [1])
    assert np.isfinite(log_loss(np.array([0.0, 1.0]), np.array([1, 0])))
    assert log_loss(np.array([0.5]), np.array([1])) == pytest.approx(np.log(2), abs=TOL)


# 2. OOD comparison --------------------------------------------------------------
def test_ood_comparison_deterministic_and_separates() -> None:
    rng = np.random.default_rng(0)
    train = rng.normal(size=(500, 3)) * [1.0, 10.0, 100.0] + [0.0, 5.0, -50.0]
    test = rng.normal(size=(200, 3)) * [1.0, 10.0, 100.0] + [0.0, 5.0, -50.0]
    mean, std = train.mean(axis=0), train.std(axis=0)
    first = compare_ood_methods(train, test, mean, std, seed=3)
    second = compare_ood_methods(train, test, mean, std, seed=3)
    assert first == second
    for item in first["experiments"]:
        for value in item["auroc"].values():
            assert 0.0 <= value <= 1.0
        if item["params"].get("k_std") == 3.0 or item["params"].get("scale_std") == 3.0:
            assert min(item["auroc"].values()) > 0.9
    json.dumps(first, allow_nan=False)


def test_knn_detector_scores_far_points_higher() -> None:
    reference = np.random.default_rng(1).normal(size=(100, 2))
    knn = KNNDistanceDetector(k=3).fit(reference)
    near, far = knn.score_samples(np.array([[0.0, 0.0], [20.0, 20.0]]))
    assert far > near >= 0
    with pytest.raises(ValueError):
        KNNDistanceDetector(k=0)
    with pytest.raises(RuntimeError):
        KNNDistanceDetector().score_samples(reference)


# 3. Fairness mitigation -------------------------------------------------------
def _biased(n: int, seed: int):
    rng = np.random.default_rng(seed)
    groups = rng.choice(["a", "b"], size=n).tolist()
    y = rng.integers(0, 2, size=n)
    shift = np.where(np.array(groups) == "b", -1.0, 0.0)  # group b under-scored
    probs = _sigmoid(2.0 * (y - 0.5) * 2 + shift + rng.normal(size=n))
    return probs, y, groups


@pytest.mark.parametrize(
    ("criterion", "gap"),
    [("equal_opportunity", "equal_opportunity_gap"),
     ("demographic_parity", "demographic_parity_gap")],
)
def test_group_thresholds_reduce_gap(criterion: str, gap: str) -> None:
    vp, vy, vg = _biased(4000, 0)
    tp, ty, tg = _biased(4000, 1)
    result = mitigate_with_group_thresholds(
        vp, vy, vg, tp, ty, tg, criterion=criterion, tolerance=0.05)
    for split in ("validation", "test"):
        before, after = result[split]["before"], result[split]["after"]
        assert after[gap] < before[gap]
        assert set(after) >= {"accuracy", "demographic_parity_gap",
                              "equal_opportunity_gap"}
    assert result["validation"]["after"][gap] <= 0.02 + TOL
    assert result["test"]["within_tolerance"] is True
    json.dumps(result, allow_nan=False)


def test_group_thresholds_small_and_unseen_groups_use_default() -> None:
    probs = np.linspace(0.01, 0.99, 50)
    y = (probs > 0.3).astype(int)
    groups = ["big"] * 45 + ["tiny"] * 5
    fitted = fit_group_thresholds(probs, y, groups, min_group_size=30)
    assert fitted["thresholds"]["tiny"] == pytest.approx(0.5, abs=TOL)
    decisions = apply_group_thresholds([0.6, 0.4], ["unseen", "unseen"], {})
    assert decisions.tolist() == [1, 0]
    with pytest.raises(ValueError):
        fit_group_thresholds(probs, y, groups, criterion="bogus")


# 4. Group split -----------------------------------------------------------------
def test_group_splitter_deterministic_no_leakage() -> None:
    splitter = GroupSplitter(SplitConfig(seed=7))
    groups = [i % 300 for i in range(3000)]
    splits = splitter.assign_many(groups)
    assert splits == GroupSplitter(SplitConfig(seed=7)).assign_many(groups)
    assert group_leakage(groups, splits) == {}
    check_group_leakage(groups, splits)
    assert set(splits) == {"train", "validation", "test"}
    assert splitter.assign(3) == splitter.assign(np.int64(3)) == splitter.assign(3.0)
    leaky = ["train", "test"] + ["train"] * 2
    assert group_leakage(["g", "g", "h", "h"], leaky) == {"g": ["test", "train"]}
    with pytest.raises(ValueError):
        check_group_leakage(["g", "g"], ["train", "test"])
    with pytest.raises(ValueError):
        splitter.assign(None)


def _adult_dataset(tmp_path: Path, rows: int = 300) -> Path:
    import download_adult

    from core_engine.data_pipeline.ingest import ingest_csv
    from core_engine.data_pipeline.schema import DatasetSchema
    from tests.test_schema_training_api import ADULT_SCHEMA, _raw_adult_rows

    lines = _raw_adult_rows(rows, seed=11).strip().splitlines()
    raw, csv = tmp_path / "adult.data", tmp_path / "adult.csv"
    raw.write_text("\n".join(lines) + "\n", encoding="utf-8")
    download_adult.convert_adult(raw, csv)
    dataset = tmp_path / "ingested"
    ingest_csv(csv, DatasetSchema.load(ADULT_SCHEMA), dataset)
    return dataset


def test_ingested_group_split_no_leakage_and_default_unchanged(tmp_path: Path) -> None:
    from core_engine.data_pipeline.ingested_dataset import IngestedParquetDataset

    dataset = _adult_dataset(tmp_path)
    groups: list = []
    splits: list[str] = []
    for split in ("train", "validation", "test"):
        ds = IngestedParquetDataset(dataset, split=split, group_column="age")
        values = ds.column_values("age")
        assert len(values) == sum(int(b["target"].numel()) for b in ds)
        groups += values
        splits += [split] * len(values)
    assert len(groups) == 300
    check_group_leakage(groups, splits)
    # Default (no group column) still uses the record split.
    default = IngestedParquetDataset(dataset, split="train")
    assert default.group_column is None
    ids = [r for b in default for r in b["record_id"].tolist()]
    from core_engine.data_pipeline.splitting import RecordSplitter
    assert all(RecordSplitter().assign(r) == "train" for r in ids)
    with pytest.raises(ValueError):
        IngestedParquetDataset(dataset, group_column="nope")
    with pytest.raises(ValueError):
        IngestedParquetDataset(dataset, group_column="income")


# Scripts --------------------------------------------------------------------
def _synthetic_run(tmp_path: Path) -> Path:
    data = tmp_path / "synthetic.parquet"
    build_parquet(BuilderConfig(data, rows=2000, batch_size=500, seed=1))
    run_dir = tmp_path / "runs" / "synthetic_run"
    run_dir.mkdir(parents=True)
    run = build_saved_run(run_dir)
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    report.update(
        data_path=str(data),
        split_config={"train_ratio": 0.7, "validation_ratio": 0.15,
                      "test_ratio": 0.15, "seed": 42},
        preprocessing_provenance={"source": {"sha256": sha256_file(data)}},
    )
    (run / "report.json").write_text(json.dumps(report), encoding="utf-8")
    write_manifest(run)
    return run


@pytest.mark.parametrize(
    ("script", "report", "extra"),
    [("compare_calibration.py", "calibration_comparison.json", []),
     ("compare_ood.py", "ood_comparison.json", ["--seed", "2"]),
     ("fairness_mitigation.py", "fairness_mitigation.json",
      ["--min-group-size", "10"])],
)
def test_phase5_scripts_synthetic_subprocess(
    tmp_path: Path, script: str, report: str, extra: list[str]
) -> None:
    run = _synthetic_run(tmp_path)
    out = tmp_path / "reports"
    cmd = [sys.executable, str(EXAMPLES / script), "--run-dir", str(run),
           "--out-root", str(out), *extra]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    done = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    payload = json.loads((out / run.name / report).read_text(encoding="utf-8"))
    assert payload["model_sha256"] == sha256_file(run / "integrity_manifest.json")
    again = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    assert again.returncode != 0  # never overwritten


def test_phase5_scripts_schema_trained_group_split(tmp_path: Path) -> None:
    import compare_calibration
    import compare_ood
    import fairness_mitigation

    from core_engine.ml_engine.schema_training import (
        TrainingConfig,
        train_from_dataset,
    )

    dataset = _adult_dataset(tmp_path, rows=400)
    run = train_from_dataset(dataset, tmp_path / "runs",
                             TrainingConfig(epochs=1, batch_size=64),
                             group_column="age")
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    assert report["split_group_column"] == "age"
    out = tmp_path / "reports"
    base = ["--run-dir", str(run), "--out-root", str(out)]
    assert compare_calibration.main(base) == 0
    assert compare_ood.main(base) == 0
    assert fairness_mitigation.main([*base, "--group-column", "sex",
                                     "--min-group-size", "5"]) == 0
    fair = json.loads((out / run.name / "fairness_mitigation.json").read_text(
        encoding="utf-8"))
    assert fair["group_column"] == "sex"
    first = (out / run.name / "ood_comparison.json").read_text(encoding="utf-8")
    (out / run.name / "ood_comparison.json").unlink()
    assert compare_ood.main(base) == 0
    second = (out / run.name / "ood_comparison.json").read_text(encoding="utf-8")
    assert json.loads(first)["experiments"] == json.loads(second)["experiments"]
