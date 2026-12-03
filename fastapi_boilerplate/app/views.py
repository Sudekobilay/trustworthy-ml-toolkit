"""Read-only endpoints for a frontend: schema, runs and registry entries.

Everything here is read-only and never returns local file paths. Listing
and detail endpoints need the trace read key (``X-Trace-Read-Key``), like
the other read endpoints; ``/model/schema`` is public like ``/model/info``.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query

from core_engine.ml_engine.evaluation_report import REPORT_NAME, load_report
from core_engine.ml_engine.lineage import lineage_summary
from core_engine.ml_engine.registry import ModelRegistry, RegistryError
from core_engine.security.integrity import sha256_file, verify_manifest
from fastapi_boilerplate.app.access import require_trace_read_access
from fastapi_boilerplate.app.logging_setup import current_request_id

RUN_FILES = ["model_state.pt", "preprocessing.json", "report.json"]
MAX_PAGE = 100
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHA = re.compile(r"^[0-9a-f]{64}$")
_LEGACY_FIELDS = [
    {"name": "feature_1", "role": "numerical", "dtype": "float"},
    {"name": "feature_2", "role": "numerical", "dtype": "float"},
    {"name": "category_id", "role": "categorical", "dtype": "int", "min": 0, "max": 3},
]


def _read_json(path: Path) -> dict | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _manifest_sha(run_dir: Path) -> str | None:
    manifest = run_dir / "integrity_manifest.json"
    return sha256_file(manifest) if manifest.is_file() else None


def _metrics_summary(report: dict) -> dict[str, object]:
    """Split metrics and fairness of an evaluation report (no slices)."""
    splits = report.get("splits") if isinstance(report.get("splits"), dict) else {}
    summary: dict[str, object] = {}
    for name, split in splits.items():
        if not isinstance(split, dict):
            continue
        summary[name] = {
            key: split.get(key)
            for key in ("count", "positive_rate", "roc_auc", "pr_auc", "brier", "ece")
        }
    return {
        "model_sha256": report.get("model_sha256"),
        "created_at_utc": report.get("created_at_utc"),
        "splits": summary,
    }


def _fairness_summary(report: dict) -> dict[str, object] | None:
    splits = report.get("splits") if isinstance(report.get("splits"), dict) else {}
    fairness = {
        name: split["fairness"]
        for name, split in splits.items()
        if isinstance(split, dict) and isinstance(split.get("fairness"), dict)
    }
    return fairness or None


def register_read_views(app: FastAPI, logger: logging.Logger) -> None:
    """Add the read-only frontend endpoints to ``app``."""

    def _fail(error: Exception, detail: str) -> HTTPException:
        logger.warning(
            "handled_error",
            extra={
                "request_id": current_request_id.get(),
                "error_type": type(error).__name__,
            },
        )
        return HTTPException(status_code=503, detail=detail)

    # Schema --------------------------------------------------------------
    @app.get("/model/schema")
    def model_schema() -> dict[str, object]:
        """Input fields the loaded model accepts (for building forms)."""
        predictor = app.state.predictor
        if predictor is None:
            raise HTTPException(status_code=503, detail="Model hazır değil.")
        contract = app.state.contract
        if contract is None:
            return {
                "source": "legacy_fixed",
                "schema_name": None,
                "schema_version": None,
                "schema_sha256": None,
                "imputation": False,
                "fields": [
                    {**field, "accepts_null": False} for field in _LEGACY_FIELDS
                ],
            }
        schema = contract.schema
        imputation = contract.imputation
        fields = []
        for spec in [*contract.numerical, *contract.categorical]:
            group = "numerical" if spec.role == "numerical" else "categorical"
            fill = imputation[group][spec.name] if imputation is not None else None
            fields.append(
                {
                    "name": spec.name,
                    "role": spec.role,
                    "dtype": spec.dtype,
                    "min": spec.min,
                    "max": spec.max,
                    "categories": (
                        list(spec.categories) if spec.categories is not None else None
                    ),
                    "accepts_null": fill is not None,
                    "imputation": fill,
                }
            )
        return {
            "source": "dataset_schema",
            "schema_name": schema.name,
            "schema_version": schema.version,
            "schema_sha256": schema.schema_sha256,
            "imputation": imputation is not None,
            "fields": fields,
        }

    # Runs ----------------------------------------------------------------
    def _runs_root() -> Path:
        root = app.state.runs_root
        if root is None:
            raise HTTPException(status_code=503, detail="Servis hazır değil.")
        return Path(root)

    def _run_summary(run_dir: Path, report: dict) -> dict[str, object]:
        schema = report.get("dataset_schema")
        return {
            "run_id": run_dir.name,
            "model_sha256": _manifest_sha(run_dir),
            "model_type": report.get("model_type"),
            "task": report.get("task"),
            "status": report.get("status"),
            "schema_name": schema.get("name") if isinstance(schema, dict) else None,
            "best_epoch": report.get("best_epoch"),
            "best_validation": report.get("best_validation"),
            "test_evaluated": report.get("test_evaluated"),
            "split_group_column": report.get("split_group_column"),
            "imputation": isinstance(report.get("imputation"), dict),
            "lineage": lineage_summary(report),
            "serving": run_dir.name == app.state.artifact_id,
        }

    def _list_run_dirs(root: Path) -> list[tuple[Path, dict]]:
        runs: list[tuple[float, str, Path, dict]] = []
        if not root.is_dir():
            return []
        for child in root.iterdir():
            if not child.is_dir() or not _RUN_ID.match(child.name):
                continue
            report_path = child / "report.json"
            if not report_path.is_file():
                continue
            report = _read_json(report_path)
            if report is None or "model_type" not in report:
                continue
            runs.append((report_path.stat().st_mtime, child.name, child, report))
        # Newest first; name breaks ties so pages are stable.
        runs.sort(key=lambda item: (-item[0], item[1]))
        return [(path, report) for _, _, path, report in runs]

    @app.get("/runs", dependencies=[Depends(require_trace_read_access)])
    def list_runs(
        limit: int = Query(20, ge=1, le=MAX_PAGE),
        offset: int = Query(0, ge=0),
    ) -> dict[str, object]:
        """Training runs under the runs root (newest first, paginated)."""
        try:
            runs = _list_run_dirs(_runs_root())
        except OSError as error:
            raise _fail(error, "Model klasörleri okunamıyor.") from error
        page = runs[offset : offset + limit]
        return {
            "total": len(runs),
            "limit": limit,
            "offset": offset,
            "items": [_run_summary(path, report) for path, report in page],
        }

    def _evaluation_report(run_dir: Path) -> dict | None:
        if run_dir.name == app.state.artifact_id and app.state.evaluation_report:
            return app.state.evaluation_report
        report_root = getattr(app.state, "report_root", None)
        if report_root is None:
            return None
        report_dir = Path(report_root) / run_dir.name
        if not (report_dir / REPORT_NAME).is_file():
            return None
        try:
            return load_report(report_dir, run_dir)
        except (ValueError, OSError):
            return None

    @app.get("/runs/{run_id}", dependencies=[Depends(require_trace_read_access)])
    def run_detail(run_id: str) -> dict[str, object]:
        """One run: training metrics and, when present, evaluation report,
        calibration and fairness summaries."""
        if not _RUN_ID.match(run_id):
            raise HTTPException(status_code=404, detail="Model bulunamadı.")
        root = _runs_root()
        run_dir = root / run_id
        report = _read_json(run_dir / "report.json") if run_dir.is_dir() else None
        if report is None or "model_type" not in report:
            raise HTTPException(status_code=404, detail="Model bulunamadı.")
        manifest = _read_json(run_dir / "integrity_manifest.json")
        try:
            verify_manifest(run_dir, manifest, expected_files=RUN_FILES)
            verified = True
        except (ValueError, OSError, TypeError, KeyError):
            verified = False
        evaluation = _evaluation_report(run_dir)
        serving = run_dir.name == app.state.artifact_id
        calibration = app.state.calibration if serving else None
        return {
            **_run_summary(run_dir, report),
            "integrity_verified": verified,
            "feature_names": report.get("feature_names"),
            "categorical_feature_names": report.get("categorical_feature_names"),
            "model_config": report.get("model_config"),
            "training_config": report.get("training_config"),
            "split_config": report.get("split_config"),
            "splits": report.get("splits"),
            "initial_validation": report.get("initial_validation"),
            "history": report.get("history"),
            "environment": report.get("environment"),
            "evaluation_report": (
                None if evaluation is None else _metrics_summary(evaluation)
            ),
            "fairness": None if evaluation is None else _fairness_summary(evaluation),
            "calibration": (
                None
                if calibration is None
                else {
                    "method": "temperature_scaling",
                    "temperature": calibration.scaler.temperature,
                    "bundle_sha256": calibration.bundle_sha256,
                }
            ),
        }

    # Registry ------------------------------------------------------------
    def _registry_models() -> dict[str, dict[str, object]]:
        path = app.state.registry_path
        if path is None:
            raise HTTPException(
                status_code=404, detail="Model kayıt defteri yapılandırılmadı."
            )
        try:
            return ModelRegistry(path).models()
        except (RegistryError, OSError) as error:
            raise _fail(error, "Model kayıt defteri okunamıyor.") from error

    def _registry_item(sha: str, info: dict[str, object]) -> dict[str, object]:
        return {
            "model_sha256": sha,
            "run_id": info.get("run_id"),
            "status": info.get("status"),
            "serving": sha == app.state.model_sha256,
            **({"lineage": info["lineage"]} if "lineage" in info else {}),
        }

    @app.get("/registry/models", dependencies=[Depends(require_trace_read_access)])
    def list_registry_models(
        limit: int = Query(20, ge=1, le=MAX_PAGE),
        offset: int = Query(0, ge=0),
        status: str | None = Query(
            None, pattern="^(registered|active|inactive|retired)$"
        ),
    ) -> dict[str, object]:
        """Registry entries, newest registration first (paginated)."""
        models = list(_registry_models().items())
        models.reverse()
        if status is not None:
            models = [item for item in models if item[1].get("status") == status]
        return {
            "total": len(models),
            "limit": limit,
            "offset": offset,
            "items": [
                _registry_item(sha, info)
                for sha, info in models[offset : offset + limit]
            ],
        }

    @app.get(
        "/registry/models/{model_sha256}",
        dependencies=[Depends(require_trace_read_access)],
    )
    def registry_model(model_sha256: str) -> dict[str, object]:
        """One registry entry with its event history (no local paths)."""
        if not _SHA.match(model_sha256):
            raise HTTPException(status_code=404, detail="Model kayıtlı değil.")
        models = _registry_models()
        info = models.get(model_sha256)
        if info is None:
            raise HTTPException(status_code=404, detail="Model kayıtlı değil.")
        try:
            events = ModelRegistry(app.state.registry_path).events()
        except (RegistryError, OSError) as error:
            raise _fail(error, "Model kayıt defteri okunamıyor.") from error
        history = [
            {key: value for key, value in event.items() if key != "run_dir"}
            for event in events
            if event.get("model_sha256") == model_sha256
        ]
        return {**_registry_item(model_sha256, info), "events": history}
