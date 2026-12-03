"""Final backend stage: frontend read endpoints, CORS, OpenAPI bodies,
explanations over many features, imputation, gated promote, drift by
calibration hash and group split in old scripts. All data in tmp dirs."""

from __future__ import annotations

import json
import shutil
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

from core_engine.data_pipeline.ingested_dataset import IngestedParquetDataset
from core_engine.data_pipeline.schema import DatasetSchema
from core_engine.ml_engine.drift_reference import build_reference, write_reference
from core_engine.ml_engine.explain import explain_record, explain_tabular
from core_engine.ml_engine.imputation import fit_imputation, validate_imputation
from core_engine.ml_engine.prediction import TabularPredictor
from core_engine.ml_engine.promotion_gate import GateResult
from core_engine.ml_engine.registry import ModelRegistry, RegistryError, manifest_sha256
from core_engine.ml_engine.schema_training import TrainingConfig, train_from_dataset
from core_engine.ml_engine.shapley import exact_shapley, permutation_shapley
from core_engine.security.integrity import build_manifest
from core_engine.tracing.store import PredictionTraceStore
from fastapi_boilerplate.app.main import create_app
from fastapi_boilerplate.app.settings import AppSettings, parse_cors_origins
from tests.artifact_helpers import (
    prepare_bound_background,
    write_background_manifest,
    write_manifest,
)
from tests.test_schema_training_api import ADULT_SCHEMA, RECORD, adult_run  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
if str(EXAMPLES) not in sys.path:
    sys.path.insert(0, str(EXAMPLES))

PREDICT = {"X-Predict-Key": "test-only-predict-key"}
READ = {"X-Trace-Read-Key": "test-only-read-key"}
TOL = 1e-6


def _read_env(monkeypatch: pytest.MonkeyPatch, run: Path) -> None:
    monkeypatch.setenv("ML_RUN_DIR", str(run))
    monkeypatch.setenv("ML_TRACE_READ_KEY", READ["X-Trace-Read-Key"])


def _without_imputation(run: Path, target_root: Path) -> Path:
    """Copy of a schema run as an older run (no imputation record)."""
    copy = target_root / f"old_{run.name}"
    shutil.copytree(run, copy)
    report = json.loads((copy / "report.json").read_text(encoding="utf-8"))
    del report["imputation"]
    (copy / "report.json").write_text(json.dumps(report), encoding="utf-8")
    (copy / "integrity_manifest.json").write_text(
        json.dumps(
            build_manifest(copy, ["model_state.pt", "preprocessing.json", "report.json"])
        ),
        encoding="utf-8",
    )
    return copy


# Shapley -----------------------------------------------------------------------
def test_permutation_shapley_efficiency_and_determinism() -> None:
    rng = np.random.default_rng(0)
    background = rng.normal(size=(20, 12))
    record = rng.normal(size=12)
    weights = rng.normal(size=12)

    def predict(rows: np.ndarray) -> np.ndarray:
        return np.tanh(rows @ weights) + 0.0 * rows[:, 0]

    values, base = permutation_shapley(predict, record, background, 32, seed=3)
    again, _ = permutation_shapley(predict, record, background, 32, seed=3)
    np.testing.assert_allclose(values, again, atol=0)
    full = float(predict(record[None, :])[0])
    assert values.sum() == pytest.approx(full - base, abs=TOL)
    assert base == pytest.approx(float(predict(background).mean()), abs=TOL)
    with pytest.raises(ValueError):
        permutation_shapley(predict, record, background, 3)


def test_permutation_shapley_is_exact_for_additive_model() -> None:
    rng = np.random.default_rng(1)
    background = rng.normal(size=(15, 5))
    record = rng.normal(size=5)
    weights = np.array([1.0, -2.0, 0.5, 0.0, 3.0])

    def predict(rows: np.ndarray) -> np.ndarray:
        return rows @ weights

    exact, _ = exact_shapley(predict, record, background)
    sampled, _ = permutation_shapley(predict, record, background, 4, seed=0)
    np.testing.assert_allclose(sampled, exact, atol=TOL)


def test_explain_record_matches_explain_tabular_for_small_case(saved_run: Path) -> None:
    write_manifest(saved_run)
    predictor = TabularPredictor(saved_run)
    rng = np.random.default_rng(2)
    bg_num = rng.normal(size=(6, 2))
    bg_cat = rng.integers(0, 4, size=6)
    old = explain_tabular(
        predictor, ["feature_1", "feature_2"], "category_id",
        np.array([0.3, -0.2]), 2, bg_num, bg_cat,
    )
    new = explain_record(
        predictor, ["feature_1", "feature_2"], ["category_id"],
        np.array([0.3, -0.2]), np.array([2]), bg_num, bg_cat,
    )
    assert new.method == "exact_shapley_interventional" and new.permutations is None
    assert new.contributions == old.contributions  # bit-identical
    assert new.base_value == old.base_value


# Imputation --------------------------------------------------------------------
def test_fit_imputation_median_and_categories() -> None:
    schema = DatasetSchema.load(ADULT_SCHEMA)
    n_num = len(schema.numerical_features)
    cats = schema.categorical_features
    numerical = np.arange(5 * n_num, dtype=np.float64).reshape(5, n_num)
    categorical = np.zeros((5, len(cats)), dtype=np.int64)
    categorical[:3, :] = 1
    record = fit_imputation(schema, [{"numerical": numerical, "categorical": categorical}])
    first = schema.numerical_features[0].name
    assert record["numerical"][first]["value"] == pytest.approx(
        float(np.median(numerical[:, 0])), abs=TOL
    )
    assert record["categorical"]["workclass"] == {
        "strategy": "explicit_category", "value": "?",
    }
    education = record["categorical"]["education"]
    assert education["strategy"] == "most_frequent"
    assert education["value"] == schema.column("education").categories[1]
    assert validate_imputation(record, schema) is record
    assert validate_imputation(None, schema) is None
    broken = json.loads(json.dumps(record))
    broken["categorical"]["education"]["value"] = "Astronaut"
    with pytest.raises(ValueError):
        validate_imputation(broken, schema)


def test_run_stores_imputation(adult_run: dict[str, Path]) -> None:  # noqa: F811
    report = json.loads((adult_run["run"] / "report.json").read_text(encoding="utf-8"))
    assert report["imputation"]["fit_split"] == "train"
    assert TabularPredictor(adult_run["run"]).imputation == report["imputation"]


@pytest.fixture
def adult_client(adult_run: dict[str, Path], monkeypatch: pytest.MonkeyPatch):  # noqa: F811
    _read_env(monkeypatch, adult_run["run"])
    with TestClient(create_app()) as client:
        yield client


def test_predict_imputes_null_and_downgrades_trust(
    adult_client: TestClient, adult_run: dict[str, Path]  # noqa: F811
) -> None:
    report = json.loads((adult_run["run"] / "report.json").read_text(encoding="utf-8"))
    fill = report["imputation"]
    missing = {**RECORD, "age": None, "workclass": None}
    filled = {
        **RECORD,
        "age": fill["numerical"]["age"]["value"],
        "workclass": fill["categorical"]["workclass"]["value"],
    }
    response = adult_client.post(
        "/predict", json={"records": [missing, filled, RECORD]}, headers=PREDICT
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["imputed_features"] == [["age", "workclass"], [], []]
    assert body["probabilities"][0] == pytest.approx(body["probabilities"][1], abs=TOL)
    assert body["trust"]["statuses"][0] != "reliable"

    what_if = adult_client.post(
        "/what-if",
        json={"record": missing, "feature": "age", "values": [30]},
        headers=PREDICT,
    )
    assert what_if.status_code == 200, what_if.text
    assert what_if.json()["imputed_features"] == ["age", "workclass"]
    assert what_if.json()["original_value"] == fill["numerical"]["age"]["value"]
    assert what_if.json()["original_probability"] == pytest.approx(
        body["probabilities"][0], abs=TOL
    )


def test_imputation_trust_downgrade_rule() -> None:
    from fastapi_boilerplate.app.main import _apply_imputation

    statuses = ["reliable", "reliable", "abstain", "human_review"]
    imputed = [[], ["a"], ["a"], ["a", "b"]]
    assert _apply_imputation(statuses, imputed, 0) == [
        "reliable", "uncertain", "abstain", "human_review",
    ]
    assert _apply_imputation(statuses, imputed, 1) == statuses
    assert _apply_imputation(statuses, None, 0) == statuses


def test_old_schema_run_still_rejects_null(
    adult_run: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    old = _without_imputation(adult_run["run"], tmp_path)
    _read_env(monkeypatch, old)
    with TestClient(create_app()) as client:
        response = client.post(
            "/predict", json={"records": [{**RECORD, "age": None}]}, headers=PREDICT
        )
        assert response.status_code == 422
        assert response.json()["detail"][0]["loc"][:4] == ["body", "records", 0, "age"]
        ok = client.post("/predict", json={"records": [RECORD]}, headers=PREDICT)
        assert ok.status_code == 200
        assert ok.json()["imputed_features"] is None
        assert client.get("/model/info").json()["capabilities"]["imputation"] is False


# Explain over many original features --------------------------------------------
def test_adult_explain_uses_sampled_method(
    adult_run: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    import build_explanation_background

    bundle = build_explanation_background.main(
        ["--run-dir", str(adult_run["run"]), "--size", "20",
         "--out-root", str(tmp_path / "explain")]
    )
    background = json.loads((bundle / "background.json").read_text(encoding="utf-8"))
    assert background["format_version"] == 2
    assert len(background["category_names"]) == 6
    _read_env(monkeypatch, adult_run["run"])
    monkeypatch.setenv("ML_EXPLAIN_DIR", str(bundle))
    with TestClient(create_app()) as client:
        caps = client.get("/model/info").json()["capabilities"]
        assert caps["explain_available"] is True
        assert caps["explain_method"] == "permutation_shapley_interventional"
        response = client.post(
            "/explain",
            json={"records": [RECORD, {**RECORD, "occupation": None}]},
            headers=PREDICT,
        )
        assert response.status_code == 200, response.text
        body = response.json()
        again = client.post(
            "/explain",
            json={"records": [RECORD, {**RECORD, "occupation": None}]},
            headers=PREDICT,
        ).json()
    assert body["method"] == "permutation_shapley_interventional"
    assert body["permutations"] == 64
    assert body == again  # seeded, deterministic
    first = body["explanations"][0]
    assert set(first["contributions"]) == {
        *[c.name for c in DatasetSchema.load(ADULT_SCHEMA).numerical_features],
        *[c.name for c in DatasetSchema.load(ADULT_SCHEMA).categorical_features],
    }
    assert sum(first["contributions"].values()) == pytest.approx(
        first["prediction"] - body["base_value"], abs=TOL
    )
    assert first["imputed_features"] == []
    assert body["explanations"][1]["imputed_features"] == ["occupation"]


def test_legacy_explain_response_still_exact(
    saved_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    background = prepare_bound_background(saved_run)
    write_background_manifest(background)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    monkeypatch.setenv("ML_EXPLAIN_DIR", str(background))
    record = {"feature_1": 0.5, "feature_2": -1.0, "category_id": 2}
    with TestClient(create_app()) as client:
        body = client.post("/explain", json={"records": [record]}, headers=PREDICT).json()
        caps = client.get("/model/info").json()["capabilities"]
    assert caps["explain_method"] == "exact_shapley_interventional"
    assert body["method"] == "exact_shapley_interventional"
    assert body["permutations"] is None
    assert body["explanations"][0]["imputed_features"] is None


# Schema, listings, details ------------------------------------------------------
def test_model_schema_endpoint(
    adult_client: TestClient, saved_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = adult_client.get("/model/schema").json()
    assert body["source"] == "dataset_schema" and body["imputation"] is True
    fields = {field["name"]: field for field in body["fields"]}
    assert fields["workclass"]["categories"][-1] == "?"
    assert fields["age"]["accepts_null"] is True
    assert fields["age"]["imputation"]["strategy"] == "median"
    assert "race" not in fields and "income" not in fields

    write_manifest(saved_run)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    with TestClient(create_app()) as client:
        legacy = client.get("/model/schema").json()
    assert legacy["source"] == "legacy_fixed"
    assert [f["name"] for f in legacy["fields"]] == [
        "feature_1", "feature_2", "category_id",
    ]


def test_runs_list_and_detail(
    adult_run: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    root = tmp_path / "runs"
    root.mkdir()
    served = Path(shutil.copytree(adult_run["run"], root / "run_b"))
    _without_imputation(adult_run["run"], root)
    (root / "not_a_run").mkdir()
    _read_env(monkeypatch, served)
    with TestClient(create_app()) as client:
        assert client.get("/runs").status_code == 401
        page = client.get("/runs", params={"limit": 1}, headers=READ).json()
        assert page["total"] == 2 and len(page["items"]) == 1
        rest = client.get("/runs", params={"limit": 1, "offset": 1}, headers=READ)
        names = {page["items"][0]["run_id"], rest.json()["items"][0]["run_id"]}
        assert names == {"run_b", f"old_{adult_run['run'].name}"}
        assert client.get("/runs", params={"limit": 101}, headers=READ).status_code == 422
        detail = client.get("/runs/run_b", headers=READ).json()
        assert detail["serving"] is True and detail["integrity_verified"] is True
        assert detail["imputation"] is True
        assert detail["model_sha256"] == manifest_sha256(served)
        assert detail["history"] and detail["evaluation_report"] is None
        assert "data_path" not in json.dumps(detail)
        for bad in ("..", "missing", "not_a_run", "%2e%2e"):
            assert client.get(f"/runs/{bad}", headers=READ).status_code == 404
    monkeypatch.setenv("ML_RUNS_ROOT", str(tmp_path / "empty"))
    with TestClient(create_app()) as client:
        assert client.get("/runs", headers=READ).json()["total"] == 0


def test_run_detail_includes_evaluation_and_fairness(
    saved_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from core_engine.ml_engine.evaluation_report import split_metrics, write_report

    write_manifest(saved_run)
    probs = [0.2, 0.8] * 40
    targets = [0, 1] * 40
    groups = [i % 2 for i in range(80)]
    reports = tmp_path / "reports"
    write_report(
        reports / saved_run.name,
        manifest_sha256(saved_run),
        {"test": split_metrics(probs, targets, groups)},
    )
    _read_env(monkeypatch, saved_run)
    monkeypatch.setenv("ML_REPORT_DIR", str(reports / saved_run.name))
    with TestClient(create_app()) as client:
        detail = client.get(f"/runs/{saved_run.name}", headers=READ).json()
        assert client.get("/model/info").json()["capabilities"]["evaluation_report"]
    assert detail["evaluation_report"]["splits"]["test"]["roc_auc"] == pytest.approx(
        1.0, abs=TOL
    )
    assert "demographic_parity_gap" in detail["fairness"]["test"]


def test_registry_models_pagination_and_detail(
    saved_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(saved_run)
    registry = ModelRegistry(tmp_path / "registry.jsonl")
    sha = registry.register(saved_run)
    registry.promote(sha, note="first")
    _read_env(monkeypatch, saved_run)
    monkeypatch.setenv("ML_REGISTRY_PATH", str(registry.path))
    with TestClient(create_app()) as client:
        page = client.get("/registry/models", headers=READ).json()
        assert page["total"] == 1 and page["items"][0]["status"] == "active"
        assert page["items"][0]["serving"] is True
        assert client.get(
            "/registry/models", params={"status": "retired"}, headers=READ
        ).json()["total"] == 0
        detail = client.get(f"/registry/models/{sha}", headers=READ).json()
        assert [e["event"] for e in detail["events"]] == ["registered", "promoted"]
        assert "run_dir" not in json.dumps(detail)
        assert client.get("/registry/models/" + "0" * 64, headers=READ).status_code == 404
        assert client.get("/registry/models/bad", headers=READ).status_code == 404
    monkeypatch.delenv("ML_REGISTRY_PATH")
    with TestClient(create_app()) as client:
        assert client.get("/registry/models", headers=READ).status_code == 404


def _save(store: PredictionTraceStore, statuses: list[str], **kwargs) -> str:
    request_id = str(uuid4())
    store.save(
        request_id=request_id,
        artifact_id="run",
        probabilities=[0.9] * len(statuses),
        calibrated=False,
        trust={
            "policy": "probability_margin_v1",
            "abstain_margin": 0.1,
            "reliable_margin": 0.3,
            "statuses": statuses,
        },
        **kwargs,
    )
    return request_id


def test_store_list_filters(tmp_path: Path) -> None:
    store = PredictionTraceStore(tmp_path / "t.db")
    try:
        first = _save(store, ["reliable"], model_sha256="a" * 64)
        second = _save(store, ["abstain", "reliable"], model_sha256="b" * 64)
        total, items = store.list_recent(decision="abstain")
        assert total == 1 and items[0]["request_id"] == second
        assert items[0]["statuses"] == ["abstain", "reliable"]
        total, _ = store.list_recent(decision="reliable")
        assert total == 2
        total, items = store.list_recent(model_sha256="a" * 64)
        assert total == 1 and items[0]["request_id"] == first
        future = datetime.now(UTC) + timedelta(hours=1)
        assert store.list_recent(since=future)[0] == 0
        assert store.list_recent(until=future)[0] == 2
        with pytest.raises(ValueError):
            store.list_recent(decision="maybe")
        with pytest.raises(ValueError):
            store.list_recent(since=datetime(2026, 1, 1))  # naive time
    finally:
        store.close()


def test_predictions_endpoint_filters(
    saved_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(saved_run)
    _read_env(monkeypatch, saved_run)
    record = {"feature_1": 0.1, "feature_2": 0.2, "category_id": 1}
    with TestClient(create_app()) as client:
        made = client.post("/predict", json={"records": [record]}, headers=PREDICT)
        status = made.json()["trust"]["statuses"][0]
        sha = manifest_sha256(saved_run)
        hit = client.get(
            "/predictions",
            params={"decision": status, "model_sha256": sha,
                    "since": "2000-01-01T00:00:00Z"},
            headers=READ,
        ).json()
        assert hit["total"] == 1 and hit["items"][0]["statuses"] == [status]
        miss = client.get(
            "/predictions", params={"model_sha256": "0" * 64}, headers=READ
        ).json()
        assert miss["total"] == 0
        for params in (
            {"decision": "maybe"},
            {"model_sha256": "xyz"},
            {"since": "2026-01-01T00:00:00"},  # no time zone
            {"limit": 101},
        ):
            assert client.get(
                "/predictions", params=params, headers=READ
            ).status_code == 422
        assert client.get("/predictions").status_code == 401


# OpenAPI, body limit, CORS --------------------------------------------------------
def test_openapi_documents_raw_bodies(
    saved_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(saved_run)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    with TestClient(create_app()) as client:
        spec = client.get("/openapi.json").json()
        too_big = client.post(
            "/predict", content=b"x" * 1_000_001,
            headers={**PREDICT, "Content-Type": "application/json"},
        )
    assert too_big.status_code == 413
    components = spec["components"]["schemas"]
    for path, names in {
        "/predict": {"PredictionRequest", "SchemaPredictionRequest"},
        "/what-if": {"WhatIfRequest", "SchemaWhatIfRequest"},
        "/explain": {"ExplanationRequest", "SchemaExplanationRequest"},
    }.items():
        body = spec["paths"][path]["post"]["requestBody"]
        refs = body["content"]["application/json"]["schema"]["anyOf"]
        assert {ref["$ref"].rsplit("/", 1)[1] for ref in refs} == names
        assert names <= set(components)
    assert "PredictionRecord" in components
    text = json.dumps(spec)
    assert "#/$defs/" not in text


def test_cors_off_by_default_and_exact_origins(
    saved_run: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(saved_run)
    monkeypatch.setenv("ML_RUN_DIR", str(saved_run))
    origin = {"Origin": "http://localhost:5173"}
    with TestClient(create_app()) as client:
        response = client.get("/health/live", headers=origin)
    assert "access-control-allow-origin" not in response.headers

    monkeypatch.setenv("ML_CORS_ORIGINS", "http://localhost:5173, https://ui.example")
    with TestClient(create_app()) as client:
        allowed = client.get("/health/live", headers=origin)
        other = client.get("/health/live", headers={"Origin": "https://evil.example"})
        preflight = client.options(
            "/predict",
            headers={**origin, "Access-Control-Request-Method": "POST",
                     "Access-Control-Request-Headers": "x-predict-key"},
        )
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "access-control-allow-credentials" not in allowed.headers
    assert "access-control-allow-origin" not in other.headers
    assert preflight.status_code == 200


@pytest.mark.parametrize(
    "value", ["*", "https://*.example.com", "localhost:5173", "https://a.example/app"]
)
def test_cors_rejects_wildcards_and_paths(value: str) -> None:
    with pytest.raises(ValueError):
        parse_cors_origins(value)
    with pytest.raises(ValueError):
        AppSettings.from_env(
            {"ML_RUN_DIR": "run", "ML_TRACE_DB": "t.db", "ML_CORS_ORIGINS": value}
        )


def test_settings_new_variables(tmp_path: Path) -> None:
    base = {"ML_RUN_DIR": str(tmp_path / "runs" / "r"), "ML_TRACE_DB": "t.db"}
    settings = AppSettings.from_env(base)
    assert settings.cors_origins == ()
    assert settings.runs_root == (tmp_path / "runs").resolve()
    assert settings.imputation_max_reliable == 0
    custom = AppSettings.from_env(
        {**base, "ML_RUNS_ROOT": str(tmp_path), "ML_IMPUTATION_MAX_RELIABLE": "2"}
    )
    assert custom.runs_root == tmp_path.resolve()
    assert custom.imputation_max_reliable == 2
    with pytest.raises(ValueError):
        AppSettings.from_env({**base, "ML_IMPUTATION_MAX_RELIABLE": "-1"})


# Promotion gate in the library ----------------------------------------------------
class _Gate:
    def __init__(self, passed: bool) -> None:
        self.passed = passed
        self.calls = 0

    def check(self, model_sha256: str, run_dir: Path) -> GateResult:
        self.calls += 1
        failures = () if self.passed else ("roc_auc too low",)
        return GateResult(self.passed, failures, {"roc_auc": 0.5}, {})


def test_promote_accepts_per_call_gate(saved_run: Path, tmp_path: Path) -> None:
    write_manifest(saved_run)
    registry = ModelRegistry(tmp_path / "registry.jsonl")
    sha = registry.register(saved_run)
    failing = _Gate(False)
    with pytest.raises(RegistryError, match="Promotion gate failed"):
        registry.promote(sha, gate=failing)
    assert registry.active() is None and failing.calls == 1
    registry.promote(sha, gate=failing, override_reason="manual review")
    event = registry.events()[-1]
    assert event["gate"]["passed"] is False
    assert event["gate_override"]["failures"] == ["roc_auc too low"]
    # Default (no gate anywhere) stays ungated.
    assert ModelRegistry(tmp_path / "other.jsonl").promotion_gate is None


def test_registry_script_uses_promote_gate(
    saved_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import model_registry

    write_manifest(saved_run)
    path = tmp_path / "registry.jsonl"
    seen: dict[str, object] = {}
    original = ModelRegistry.promote

    def spy(self, model_sha256, note="", override_reason=None, gate=None):
        seen["gate"] = gate
        return original(self, model_sha256, note, override_reason, gate)

    monkeypatch.setattr(ModelRegistry, "promote", spy)
    assert model_registry.main(
        ["--registry", str(path), "register", "--run-dir", str(saved_run)]
    ) == 0
    sha = manifest_sha256(saved_run)
    code = model_registry.main(
        ["--registry", str(path), "promote", "--sha", sha,
         "--reports-root", str(tmp_path / "reports")]
    )
    assert code == 1  # no evaluation report -> gate fails
    assert type(seen["gate"]).__name__ == "PromotionGate"


# Drift by calibration hash ----------------------------------------------------------
def test_drift_reference_separates_by_calibration_hash(
    saved_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(saved_run)
    sha = manifest_sha256(saved_run)
    with pytest.raises(ValueError):
        build_reference(sha, [0.1, 0.9], False, calibration_sha256="c" * 64)
    reference = build_reference(
        sha, list(np.linspace(0.05, 0.95, 50)), True,
        calibration_sha256="c" * 64,
        lineage={"dataset_sha256": "d" * 64, "split_sha256": None},
    )
    write_reference(tmp_path / "drift", reference)
    store = PredictionTraceStore(tmp_path / "traces.db")
    try:
        for calibration in ("c" * 64, "e" * 64, None):
            store.save(
                request_id=str(uuid4()),
                artifact_id="run",
                probabilities=[0.5],
                calibrated=calibration is not None,
                model_sha256=sha,
                calibration_sha256=calibration,
            )
        by_hash = store.recent_values(10, sha, True, "c" * 64)
        by_flag = store.recent_values(10, sha, True)
        assert len(by_hash["probabilities"]) == 1
        assert len(by_flag["probabilities"]) == 2
    finally:
        store.close()

    _read_env(monkeypatch, saved_run)
    monkeypatch.setenv("ML_DRIFT_REFERENCE_DIR", str(tmp_path / "drift"))
    with TestClient(create_app()) as client:
        body = client.get("/monitoring/drift", headers=READ).json()
    assert body["separated_by"] == "calibration_sha256"
    assert body["calibration_sha256"] == "c" * 64
    assert body["reference_lineage"]["dataset_sha256"] == "d" * 64


def test_old_drift_reference_uses_flag(
    saved_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_manifest(saved_run)
    reference = build_reference(manifest_sha256(saved_run), [0.2, 0.8], False)
    del reference["calibration_sha256"]  # as written by older versions
    write_reference(tmp_path / "drift", reference)
    _read_env(monkeypatch, saved_run)
    monkeypatch.setenv("ML_DRIFT_REFERENCE_DIR", str(tmp_path / "drift"))
    with TestClient(create_app()) as client:
        body = client.get("/monitoring/drift", headers=READ).json()
    assert body["separated_by"] == "calibrated_flag"
    assert body["calibration_sha256"] is None


# Old scripts honour the group split ---------------------------------------------------
@pytest.fixture(scope="module")
def group_run(adult_run: dict[str, Path], tmp_path_factory) -> Path:  # noqa: F811
    root = tmp_path_factory.mktemp("group_runs")
    return train_from_dataset(
        adult_run["dataset"], root, TrainingConfig(epochs=1, batch_size=64),
        group_column="native_country",
    )


def _group_ids(dataset: Path, split: str, group: str | None) -> set[int]:
    return {
        int(i)
        for batch in IngestedParquetDataset(dataset, 64, split, group_column=group)
        for i in batch["record_id"].tolist()
    }


def test_robustness_split_arrays_use_group_split(
    group_run: Path, adult_run: dict[str, Path]  # noqa: F811
) -> None:
    import robustness_report

    report = json.loads((group_run / "report.json").read_text(encoding="utf-8"))
    assert report["split_group_column"] == "native_country"
    numerical, _, _ = robustness_report._split_arrays(report, "validation")
    grouped = _group_ids(adult_run["dataset"], "validation", "native_country")
    assert numerical.shape[0] == len(grouped)


def test_fairness_report_script_on_group_split(
    group_run: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import fairness_report

    assert fairness_report.main(
        ["--run-dir", str(group_run), "--min-group-size", "1"]
    ) == 0
    out = capsys.readouterr().out
    assert "grup: race" in out


def test_build_bound_ood_on_group_split_run(group_run: Path, tmp_path: Path) -> None:
    import build_bound_ood

    from core_engine.security.ood_bundle import load_bound_ood

    directory = build_bound_ood.main(
        ["--run-dir", str(group_run), "--out-root", str(tmp_path / "ood")]
    )
    policy = json.loads((directory / "policy.json").read_text(encoding="utf-8"))
    assert policy["split_group_column"] == "native_country"
    assert policy["split_algorithm"] != "record-split-v1"
    bundle = load_bound_ood(directory, group_run)
    assert len(bundle.feature_names) == 6
