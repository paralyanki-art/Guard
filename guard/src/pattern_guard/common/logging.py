"""Структурированное журналирование событий безопасности.

Формат записи — JSON в одну строку, что позволяет без преобразований
передавать журнал в системы класса SIEM и в сборщики логов кластера.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from typing import Any


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": round(record.created, 6),
            "time": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
            "level": record.levelname.lower(),
            "service": getattr(record, "service", "-"),
            "message": record.getMessage(),
        }
        extra = getattr(record, "extra_fields", None)
        if extra:
            payload.update(extra)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(service: str, level: int = logging.INFO) -> logging.LoggerAdapter:
    """Настраивает корневой обработчик и возвращает адаптер с именем сервиса."""
    root = logging.getLogger()
    if not any(isinstance(h, logging.StreamHandler) for h in root.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        root.addHandler(handler)
    root.setLevel(level)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    return logging.LoggerAdapter(logging.getLogger(service), {"service": service})


def log_event(
    logger: logging.LoggerAdapter,
    level: int,
    message: str,
    **fields: Any,
) -> None:
    """Пишет событие с дополнительными полями в структурированный журнал."""
    logger.log(level, message, extra={"service": logger.extra["service"], "extra_fields": fields})
