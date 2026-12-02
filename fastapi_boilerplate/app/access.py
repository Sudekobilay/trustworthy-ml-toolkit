"""Tahmin oluşturma ve kayıt okuma için ayrı erişim kontrolleri."""

from __future__ import annotations

import os
import secrets

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

trace_read_key = APIKeyHeader(
    name="X-Trace-Read-Key",
    scheme_name="TraceReadKey",
    auto_error=False,
)

prediction_key = APIKeyHeader(
    name="X-Predict-Key",
    scheme_name="PredictionKey",
    auto_error=False,
)

feedback_key = APIKeyHeader(
    name="X-Feedback-Key",
    scheme_name="FeedbackKey",
    auto_error=False,
)


def _check_key(
    provided_key: str | None,
    environment_name: str,
) -> None:
    """Beklenen sunucu anahtarını sabit süreli karşılaştırmayla kontrol et."""
    expected_key = os.environ.get(environment_name)

    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="Bu işlem için erişim yapılandırılmamış.",
        )

    if provided_key is None or not secrets.compare_digest(
        provided_key.encode("utf-8"),
        expected_key.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=401,
            detail="Bu işlem için geçerli erişim anahtarı gerekli.",
        )


def require_trace_read_access(
    provided_key: str | None = Security(trace_read_key),
) -> None:
    """Tahmin kaydı okuma iznini doğrula."""
    _check_key(provided_key, "ML_TRACE_READ_KEY")


def require_prediction_access(
    provided_key: str | None = Security(prediction_key),
) -> None:
    """Tahmin oluşturma iznini doğrula."""
    _check_key(provided_key, "ML_PREDICT_KEY")

def require_feedback_access(
    provided_key: str | None = Security(feedback_key),
) -> None:
    """Geri bildirim (etiket) yazma iznini doğrula."""
    _check_key(provided_key, "ML_FEEDBACK_KEY")
