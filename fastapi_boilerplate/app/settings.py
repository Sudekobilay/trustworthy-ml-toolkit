"""API'nin ortam değişkenlerinden okunan çalışma ayarları."""

from __future__ import annotations

import math
import os
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from fastapi_boilerplate.app.logging_setup import parse_log_level


def parse_cors_origins(value: str | None) -> tuple[str, ...]:
    """ML_CORS_ORIGINS: comma-separated exact origins; empty = CORS off.

    Wildcards and paths are rejected (fail closed), e.g. ``*`` or
    ``https://*.example.com`` or ``https://a.example/app``.
    """
    origins: list[str] = []
    for item in (value or "").split(","):
        origin = item.strip().rstrip("/")
        if not origin:
            continue
        scheme, sep, rest = origin.partition("://")
        if (
            "*" in origin
            or not sep
            or scheme not in ("http", "https")
            or not rest
            or "/" in rest
            or any(ch.isspace() for ch in origin)
        ):
            raise ValueError(
                "ML_CORS_ORIGINS must list exact http(s) origins "
                "(no wildcard, no path)."
            )
        if origin not in origins:
            origins.append(origin)
    return tuple(origins)


@dataclass(frozen=True)
class AppSettings:
    """Uygulama açılırken okunup doğrulanan ayarlar."""

    run_directory: Path
    trace_database: Path
    prediction_limit: int = 60
    prediction_window_seconds: float = 60.0
    ood_directory: Path | None = None
    explain_directory: Path | None = None
    registry_path: Path | None = None
    calibration_directory: Path | None = None
    report_directory: Path | None = None
    drift_reference_directory: Path | None = None
    abstain_margin: float = 0.10
    reliable_margin: float = 0.30
    store_inputs: bool = False
    input_retention_days: int | None = None
    cors_origins: tuple[str, ...] = ()
    # Folder listed by GET /runs; default: the parent of ML_RUN_DIR.
    runs_root: Path | None = None
    # A record keeps "reliable" only if at most this many features were imputed.
    imputation_max_reliable: int = 0

    @classmethod
    def from_env(
        cls,
        environment: Mapping[str, str] | None = None,
    ) -> AppSettings:
        """Ortamı oku; hatalı ayarlarda servis başlamadan hata ver."""
        env = os.environ if environment is None else environment

        run_directory = env.get("ML_RUN_DIR", "").strip()
        trace_database = env.get("ML_TRACE_DB", "").strip()
        ood_directory = env.get("ML_OOD_DIR", "").strip()
        explain_directory = env.get("ML_EXPLAIN_DIR", "").strip()
        registry_path = env.get("ML_REGISTRY_PATH", "").strip()
        calibration_directory = env.get("ML_CALIBRATION_DIR", "").strip()
        report_directory = env.get("ML_REPORT_DIR", "").strip()
        drift_directory = env.get("ML_DRIFT_REFERENCE_DIR", "").strip()
        abstain_margin = float(env.get("ML_ABSTAIN_MARGIN", "").strip() or "0.10")
        reliable_margin = float(env.get("ML_RELIABLE_MARGIN", "").strip() or "0.30")
        if not 0.0 <= abstain_margin < reliable_margin <= 0.5:
            raise ValueError("Guven esikleri 0 <= abstain < reliable <= 0.5 olmali.")
        # Geçersiz log seviyesi açılışı durdurur (fail-closed).
        parse_log_level(env.get("ML_LOG_LEVEL"))
        if not run_directory:
            raise ValueError("ML_RUN_DIR ortam değişkeni tanımlanmalıdır.")

        if not trace_database:
            raise ValueError("ML_TRACE_DB ortam değişkeni tanımlanmalıdır.")

        try:
            limit = int(env.get("ML_PREDICTION_LIMIT", "60"))
        except ValueError as error:
            raise ValueError(
                "ML_PREDICTION_LIMIT pozitif tam sayı olmalıdır."
            ) from error

        try:
            window = float(env.get("ML_PREDICTION_WINDOW_SECONDS", "60"))
        except ValueError as error:
            raise ValueError(
                "ML_PREDICTION_WINDOW_SECONDS pozitif sayı olmalıdır."
            ) from error

        if limit <= 0:
            raise ValueError("ML_PREDICTION_LIMIT pozitif olmalıdır.")

        if not math.isfinite(window) or window <= 0:
            raise ValueError(
                "ML_PREDICTION_WINDOW_SECONDS sonlu ve pozitif olmalıdır."
            )

        # Tahmin ve okuma yetkileri ayrı tutulur. Aynı anahtar verilirse
        # tahmin yapabilen herkes geçmiş kayıtları da okuyabilirdi.
        predict_key = env.get("ML_PREDICT_KEY", "")
        read_key = env.get("ML_TRACE_READ_KEY", "")
        if predict_key and read_key and secrets.compare_digest(
            predict_key.encode("utf-8"),
            read_key.encode("utf-8"),
        ):
            raise ValueError(
                "ML_PREDICT_KEY ve ML_TRACE_READ_KEY farklı olmalıdır."
            )

        feedback_key = env.get("ML_FEEDBACK_KEY", "")
        for other_name, other_key in (
            ("ML_PREDICT_KEY", predict_key),
            ("ML_TRACE_READ_KEY", read_key),
        ):
            if feedback_key and other_key and secrets.compare_digest(
                feedback_key.encode("utf-8"),
                other_key.encode("utf-8"),
            ):
                raise ValueError(f"ML_FEEDBACK_KEY ve {other_name} farklı olmalıdır.")

        store_inputs_text = env.get("ML_STORE_INPUTS", "").strip().lower()
        if store_inputs_text in ("", "false", "0"):
            store_inputs = False
        elif store_inputs_text in ("true", "1"):
            store_inputs = True
        else:
            raise ValueError("ML_STORE_INPUTS true/false/1/0 olmalıdır.")

        retention_text = env.get("ML_INPUT_RETENTION_DAYS", "").strip()
        retention_days = None
        if retention_text:
            if not retention_text.isdigit() or int(retention_text) <= 0:
                raise ValueError(
                    "ML_INPUT_RETENTION_DAYS pozitif tam sayı olmalıdır."
                )
            retention_days = int(retention_text)

        imputation_text = env.get("ML_IMPUTATION_MAX_RELIABLE", "").strip() or "0"
        if not imputation_text.isdigit():
            raise ValueError(
                "ML_IMPUTATION_MAX_RELIABLE must be a non-negative integer."
            )
        runs_root = env.get("ML_RUNS_ROOT", "").strip()
        resolved_run = Path(run_directory).resolve()

        return cls(
            cors_origins=parse_cors_origins(env.get("ML_CORS_ORIGINS")),
            runs_root=Path(runs_root).resolve() if runs_root else resolved_run.parent,
            imputation_max_reliable=int(imputation_text),
            store_inputs=store_inputs,
            input_retention_days=retention_days,
            run_directory=resolved_run,
            trace_database=Path(trace_database).resolve(),
            prediction_limit=limit,
            prediction_window_seconds=window,
            ood_directory=(
                Path(ood_directory).resolve() if ood_directory else None
            ),
            registry_path=Path(registry_path).resolve() if registry_path else None,
            calibration_directory=(
                Path(calibration_directory).resolve() if calibration_directory else None
            ),
            report_directory=(
                Path(report_directory).resolve() if report_directory else None
            ),
            drift_reference_directory=(
                Path(drift_directory).resolve() if drift_directory else None
            ),
            abstain_margin=abstain_margin,
            reliable_margin=reliable_margin,
            explain_directory=(
                Path(explain_directory).resolve() if explain_directory else None
            ),
        )