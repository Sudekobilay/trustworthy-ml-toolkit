"""Standart kütüphane ile JSON formatlı uygulama logları."""

from __future__ import annotations

import json
import logging
import re
from contextvars import ContextVar
from datetime import UTC, datetime

LOGGER_NAME = "trustworthy_ml.api"
REQUEST_ID_HEADER = "X-Request-ID"
_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9-]{1,64}$")
current_request_id: ContextVar[str | None] = ContextVar(
    "current_request_id", default=None
)
_HANDLER_MARK = "_trustworthy_ml_json"
_VALID_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")

# Log satırına yalnızca bu alanlar yazılır. Gövde, başlık, anahtar ve
# sorgu parametresi bu listede olmadığı için loga giremez.
_ALLOWED_FIELDS = (
    "request_id",
    "method",
    "route",
    "status_code",
    "duration_ms",
    "error_type",
)


class JsonFormatter(logging.Formatter):
    """Her kaydı tek satırlık JSON nesnesine çevir."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in _ALLOWED_FIELDS:
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def parse_log_level(value: str | None) -> int:
    """ML_LOG_LEVEL değerini doğrula; boşsa INFO kullan."""
    name = (value or "").strip().upper() or "INFO"
    if name not in _VALID_LEVELS:
        raise ValueError(f"ML_LOG_LEVEL şunlardan biri olmalı: {_VALID_LEVELS}")
    return getattr(logging, name)


def configure_logging(level: int) -> logging.Logger:
    """API logger'ını kur; tekrar çağrılırsa ikinci handler eklemez."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    if not any(getattr(h, _HANDLER_MARK, False) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        setattr(handler, _HANDLER_MARK, True)
        logger.addHandler(handler)
    return logger


def accept_request_id(value: str | None) -> str | None:
    """Gelen kimlik güvenli biçimdeyse döndür, değilse None."""
    if value is not None and _REQUEST_ID_PATTERN.fullmatch(value):
        return value
    return None
