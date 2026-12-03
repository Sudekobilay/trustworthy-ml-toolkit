"""Phase 4: environment info, slices, robustness, explanation consistency,
promotion gate. Everything runs in tmp dirs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from core_engine.data_pipeline.parquet_builder import BuilderConfig, build_parquet
from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.environment import environment_info, git_commit
from core_engine.ml_engine.evaluation_report import (
    load_report,
    slice_metrics,
    split_metrics,
    write_report,
)
from core_engine.ml_engine.explain import explain_tabular
from core_engine.ml_engine.prediction import TabularPredictor
from core_engine.ml_engine.promotion_gate import PromotionGate
from core_engine.ml_engine.registry import ModelRegistry, RegistryError
from core_engine.ml_engine.robustness import run_robustness
from core_engine.ml_engine.shapley import exact_shapley
from core_engine.security.integrity import sha256_file
from tests.artifact_helpers import build_saved_run, write_manifest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))
TOL = 1e-6


# 1. Environment ---------------------------------------------------------------
def test_environment_info_fields() -> None:
    info = environment_info()
    assert info["python"] and info["platform"]
    libs = info["libraries"]
    assert set(libs) >= {"numpy", "torch", "scikit-learn", "pandas", "pyarrow"}
    assert libs["numpy"] is not None
    commit = info["git_commit"]
    assert commit is None or len(commit) in (40, 64)
    json.dumps(info, allow_nan=False)


def test_git_commit_outside_repo_is_none(tmp_path: Path) -> None:
    assert git_commit(tmp_path) is None
    assert git_commit(tmp_path / "missing") is None


def test_old_run_without_environment_still_loads(tmp_path: Path) -> None:
    run = build_saved_run(tmp_path)
    write_manifest(run)
    assert "environment" not in load_verified_artifacts(run).report


# 2. Slices -------------------------------------------------------------------
def _probs(n: int, seed: int = 0) -> tuple[list[float], list[int]]:
    rng = np.random.default_rng(seed)
    targets = rng.integers(0, 2, n)
    probs = np.clip(0.3 * targets + 0.35 + rng.normal(0, 0.15, n), 0.01, 0.99)
    return probs.tolist(), targets.tolist()


def test_slice_metrics_thresholds() -> None:
    probs, targets = _probs(130)
    values = ["a"] * 100 + ["b"] * 25 + ["c"] * 5
    for i in range(125, 130):
        targets[i] = 1  # single-class slice
    result = slice_metrics(probs, targets, values, min_samples=30)
    assert [result[k]["n"] for k in "abc"] == [100, 25, 5]
    assert result["a"]["reliable"] is True
    assert 0.0 <= result["a"]["roc_auc"] <= 1.0
    assert result["a"]["ece"] is not None
    for key in "bc":
        assert result[key]["reliable"] is False
        assert result[key]["roc_auc"] is None and result[key]["ece"] is None
    assert result["c"]["positive_rate"] == pytest.approx(1.0, abs=TOL)
    with pytest.raises(ValueError):
        slice_metrics(probs, targets, values[:-1])


def test_split_metrics_contains_slices_and_report_roundtrip(tmp_path: Path) -> None:
    probs, targets = _probs(200)
    groups = [i % 4 for i in range(200)]
    sex = ["F" if i % 3 else "M" for i in range(200)]
    metrics = split_metrics(probs, targets, groups, slices={"sex": sex})
    columns = metrics["slices"]["columns"]
    assert set(columns) == {"category", "sex"}
    assert sum(v["n"] for v in columns["sex"].values()) == 200
    run = tmp_path / "run"
    run.mkdir()
    (run / "integrity_manifest.json").write_text("{}", encoding="utf-8")
    write_report(tmp_path / "rep", sha256_file(run / "integrity_manifest.json"),
                 {"test": metrics})
    loaded = load_report(tmp_path / "rep", run)
    assert "environment" in loaded
    assert loaded["splits"]["test"]["slices"]["min_samples"] == 30


# 3. Robustness ---------------------------------------------------------------
def _linear_predict(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(1.5 * x[:, 0] - 0.8 * x[:, 1] + 0.1 * c[:, 0])))


def _linear_data(n: int = 400):
    rng = np.random.default_rng(3)
    x = rng.normal(size=(n, 2))
    c = rng.integers(0, 4, (n, 1))
    y = (rng.random(n) < _linear_predict(x, c)).astype(np.int64)
    return x, c, y


def test_robustness_deterministic_and_deltas() -> None:
    x, c, y = _linear_data()
    args = (_linear_predict, x, c, y, x.mean(0), x.std(0))
    first = run_robustness(*args, feature_names=["f1", "f2"], seed=7)
    second = run_robustness(*args, feature_names=["f1", "f2"], seed=7)
    assert json.dumps(first) == json.dumps(second)
    other = run_robustness(*args, feature_names=["f1", "f2"], seed=8)
    assert json.dumps(first) != json.dumps(other)
    kinds = {e["kind"] for e in first["experiments"]}
    assert kinds == {"gaussian_noise", "missingness", "covariate_shift"}
    for exp in first["experiments"]:
        for name, delta in exp["delta"].items():
            assert delta == pytest.approx(
                exp["metrics"][name] - first["clean"][name], abs=TOL
            )
    noise = [e for e in first["experiments"] if e["kind"] == "gaussian_noise"]
    assert noise[-1]["delta"]["roc_auc"] < 0  # strong noise hurts ranking


def test_robustness_zero_perturbation_is_clean() -> None:
    x, c, y = _linear_data()
    result = run_robustness(
        _linear_predict, x, c, y, x.mean(0), x.std(0),
        noise_scales=(0.0,), missing_rates=(0.0,), shift_ks=(0.0,),
    )
    for exp in result["experiments"]:
        for delta in exp["delta"].values():
            assert abs(delta) <= TOL


def test_missingness_imputes_train_mean() -> None:
    x, c, y = _linear_data(50)
    seen = []

    def predict(values, cats):
        seen.append(values.copy())
        return _linear_predict(values, cats)

    mean = np.array([9.0, -9.0])
    run_robustness(predict, x, c, y, mean, x.std(0), noise_scales=(),
                   missing_rates=(1.0,), shift_ks=())
    assert np.allclose(seen[-1], mean[None, :], atol=TOL)


def test_robustness_rejects_bad_input() -> None:
    x, c, y = _linear_data(20)
    with pytest.raises(ValueError):
        run_robustness(_linear_predict, x, c, y[:-1], x.mean(0), x.std(0))
    with pytest.raises(ValueError):
        run_robustness(_linear_predict, x, c, y, x.mean(0), x.std(0),
                       missing_rates=(1.5,))


def _synthetic_run(tmp_path: Path) -> Path:
    data = tmp_path / "synthetic.parquet"
    build_parquet(BuilderConfig(data, rows=400, batch_size=100, seed=1))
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


def test_robustness_script_synthetic_subprocess(tmp_path: Path) -> None:
    run = _synthetic_run(tmp_path)
    out = tmp_path / "reports"
    cmd = [sys.executable, str(EXAMPLES / "robustness_report.py"),
           "--run-dir", str(run), "--out-root", str(out), "--seed", "3"]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    done = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    payload = json.loads((out / run.name / "robustness_report.json").read_text(
        encoding="utf-8"))
    assert payload["split"] == "test" and payload["count"] > 0
    assert payload["model_sha256"] == sha256_file(run / "integrity_manifest.json")
    again = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    assert again.returncode != 0  # never overwritten


def test_robustness_script_schema_trained(tmp_path: Path) -> None:
    import download_adult
    import robustness_report

    from core_engine.data_pipeline.ingest import ingest_csv
    from core_engine.data_pipeline.schema import DatasetSchema
    from core_engine.ml_engine.schema_training import (
        TrainingConfig,
        train_from_dataset,
    )
    from tests.test_schema_training_api import ADULT_SCHEMA, _raw_adult_rows

    lines = _raw_adult_rows(200, seed=5).strip().splitlines()
    csv = tmp_path / "adult.csv"
    raw = tmp_path / "adult.data"
    raw.write_text("\n".join(lines) + "\n", encoding="utf-8")
    download_adult.convert_adult(raw, csv)
    dataset = tmp_path / "ingested"
    ingest_csv(csv, DatasetSchema.load(ADULT_SCHEMA), dataset)
    run = train_from_dataset(dataset, tmp_path / "runs",
                             TrainingConfig(epochs=1, batch_size=64))
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    assert report["environment"]["libraries"]["torch"] is not None
    out = tmp_path / "reports"
    args = ["--run-dir", str(run), "--out-root", str(out),
            "--split", "validation"]
    assert robustness_report.main(args) == 0
    first = (out / run.name / "robustness_report.json").read_text(encoding="utf-8")
    (out / run.name / "robustness_report.json").unlink()
    assert robustness_report.main(args) == 0
    second = (out / run.name / "robustness_report.json").read_text(encoding="utf-8")
    assert json.loads(first)["experiments"] == json.loads(second)["experiments"]


# 4. Explanation consistency ---------------------------------------------------
def test_shapley_efficiency_symmetry_dummy() -> None:
    rng = np.random.default_rng(0)
    background = rng.normal(size=(16, 4))
    record = np.array([1.0, 1.0, -0.5, 3.0])

    def predict(rows):  # f symmetric in x0,x1; x3 is a dummy
        return np.tanh(rows[:, 0] + rows[:, 1]) + rows[:, 2] ** 2 + 0.0 * rows[:, 3]

    # make x0/x1 exchangeable in the background as well
    background[:, 1] = background[:, 0]
    values, base = exact_shapley(predict, record, background)
    full = float(predict(record[None, :])[0])
    assert values.sum() == pytest.approx(full - base, abs=TOL)
    assert base == pytest.approx(float(predict(background).mean()), abs=TOL)
    assert values[0] == pytest.approx(values[1], abs=TOL)
    assert values[3] == pytest.approx(0.0, abs=TOL)


def test_explanation_real_model_efficiency_and_determinism(tmp_path: Path) -> None:
    run = build_saved_run(tmp_path)
    write_manifest(run)
    predictor = TabularPredictor(run)
    rng = np.random.default_rng(1)
    bg_num = rng.normal(size=(12, 2))
    bg_cat = rng.integers(0, 4, 12)
    names = ["feature_1", "feature_2"]

    def explain():
        return explain_tabular(predictor, names, "category_id",
                               np.array([0.4, -1.2]), 2, bg_num, bg_cat)

    first = explain()
    total = sum(first.contributions.values())
    assert total == pytest.approx(first.prediction - first.base_value, abs=TOL)
    for _ in range(3):
        again = explain()
        assert again.prediction == pytest.approx(first.prediction, abs=TOL)
        assert again.base_value == pytest.approx(first.base_value, abs=TOL)
        for key, value in first.contributions.items():
            assert again.contributions[key] == pytest.approx(value, abs=TOL)


def test_explanation_record_equal_to_background_has_zero_attributions(
    tmp_path: Path,
) -> None:
    run = build_saved_run(tmp_path)
    write_manifest(run)
    predictor = TabularPredictor(run)
    record = np.array([0.3, 0.7])
    result = explain_tabular(predictor, ["feature_1", "feature_2"], "category_id",
                             record, 1, record[None, :], np.array([1]))
    for value in result.contributions.values():
        assert value == pytest.approx(0.0, abs=TOL)


# 5. Promotion gate -----------------------------------------------------------
def _gated(tmp_path: Path, **kwargs):
    run = tmp_path / "runs" / "run_a"
    run.mkdir(parents=True)
    (run / "integrity_manifest.json").write_text('{"run": "a"}', encoding="utf-8")
    gate = PromotionGate(tmp_path / "reports", **kwargs)
    registry = ModelRegistry(tmp_path / "events.jsonl", promotion_gate=gate)
    sha = registry.register(run)
    return registry, run, sha


def _report(tmp_path: Path, run: Path, sha: str, good: bool) -> None:
    if good:
        probs = [0.1, 0.2, 0.8, 0.9] * 50
    else:
        probs = [0.9, 0.2, 0.8, 0.1] * 50
    targets = [0, 0, 1, 1] * 50
    groups = [i % 2 for i in range(200)]
    write_report(tmp_path / "reports" / run.name, sha,
                 {"test": split_metrics(probs, targets, groups)})


def test_gate_refuses_missing_report_and_override_is_logged(tmp_path: Path) -> None:
    registry, run, sha = _gated(tmp_path)
    with pytest.raises(RegistryError, match="missing"):
        registry.promote(sha)
    assert registry.active() is None
    with pytest.raises(RegistryError):
        registry.promote(sha, override_reason="   ")
    registry.promote(sha, override_reason="hotfix approved by owner")
    assert registry.active() == sha
    event = registry.events()[-1]
    assert event["gate_override"]["reason"] == "hotfix approved by owner"
    assert event["gate"]["passed"] is False
    # Plain (ungated) reader still parses the log.
    assert ModelRegistry(tmp_path / "events.jsonl").active() == sha


def test_gate_thresholds(tmp_path: Path) -> None:
    registry, run, sha = _gated(tmp_path, min_roc_auc=0.8, max_ece=0.3)
    _report(tmp_path, run, sha, good=False)
    with pytest.raises(RegistryError, match="roc_auc"):
        registry.promote(sha)
    registry2, run2, sha2 = _gated(tmp_path / "b", min_roc_auc=0.8, max_ece=0.3)
    _report(tmp_path / "b", run2, sha2, good=True)
    registry2.promote(sha2)
    event = registry2.events()[-1]
    assert event["gate"]["passed"] is True and "gate_override" not in event


def test_gate_fairness_and_wrong_model(tmp_path: Path) -> None:
    registry, run, sha = _gated(tmp_path, min_roc_auc=0.5, max_ece=1.0,
                                max_fairness_gap=-1.0)
    _report(tmp_path, run, sha, good=True)
    with pytest.raises(RegistryError, match="fairness_gap"):
        registry.promote(sha)
    other, run_b, sha_b = _gated(tmp_path / "x")
    _report(tmp_path / "x", run_b, "0" * 64, good=True)
    with pytest.raises(RegistryError, match="invalid"):
        other.promote(sha_b)


def test_registry_cli_gate(tmp_path: Path) -> None:
    import model_registry

    run = tmp_path / "runs" / "run_a"
    run.mkdir(parents=True)
    (run / "integrity_manifest.json").write_text('{"run": "a"}', encoding="utf-8")
    events = tmp_path / "events.jsonl"
    sha = ModelRegistry(events).register(run)
    base = ["--registry", str(events), "promote", "--sha", sha,
            "--reports-root", str(tmp_path / "reports")]
    assert model_registry.main(base) == 1
    assert model_registry.main([*base, "--override-reason", "manual check"]) == 0
    assert ModelRegistry(events).events()[-1]["gate_override"]["reason"] == (
        "manual check"
    )
