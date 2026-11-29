"""API'nin ortam değişkenlerinden okunan çalışma ayarları."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppSettings:
    """Uygulama açılırken okunup doğrulanan ayarlar."""

    run_directory: Path
    trace_database: Path
    prediction_limit: int = 60
    prediction_window_seconds: float = 60.0
    ood_directory: Path | None = None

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

        return cls(
            run_directory=Path(run_directory).resolve(),
            trace_database=Path(trace_database).resolve(),
            prediction_limit=limit,
            prediction_window_seconds=window,
            ood_directory=(
                Path(ood_directory).resolve() if ood_directory else None
            ),
        )