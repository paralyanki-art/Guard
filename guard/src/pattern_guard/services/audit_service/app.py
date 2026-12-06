"""Микросервис аудита и регистрации инцидентов (audit-service).

Принимает события безопасности от шлюза и сервиса безопасности, хранит их
в кольцевом буфере, публикует агрегаты в формате Prometheus и отдаёт выборку
инцидентов в формате, пригодном для передачи в систему класса SIEM.
Отделение аудита в самостоятельный микросервис обеспечивает сохранность
журнала при компрометации любого из остальных компонентов паттерна.
"""

from __future__ import annotations

import time
from collections import Counter, deque

from fastapi import FastAPI

from pattern_guard.common.config import Settings, get_settings
from pattern_guard.common.logging import configure_logging
from pattern_guard.common.metrics import AUDIT_EVENTS_TOTAL, metrics_router
from pattern_guard.common.schemas import AuditEvent

SERVICE = "audit-service"
BUFFER_SIZE = 50_000


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    configure_logging(SERVICE)
    app = FastAPI(title="Guard · audit-service", version="1.0.0")

    events: deque[AuditEvent] = deque(maxlen=BUFFER_SIZE)
    app.state.settings = cfg
    app.state.events = events

    @app.post("/audit/events", status_code=202)
    def ingest(event: AuditEvent) -> dict:
        events.append(event)
        AUDIT_EVENTS_TOTAL.labels(event=event.event, severity=event.severity).inc()
        return {"accepted": True}

    @app.get("/audit/events")
    def list_events(
        subject_id: str | None = None,
        severity: str | None = None,
        limit: int = 100,
    ) -> dict:
        selected = [
            event
            for event in events
            if (subject_id is None or event.subject_id == subject_id)
            and (severity is None or event.severity == severity)
        ]
        return {
            "total": len(selected),
            "items": [event.model_dump() for event in selected[-limit:]],
        }

    @app.get("/audit/incidents")
    def incidents() -> dict:
        """Сводка по инцидентам: субъект, пиковый риск, число срабатываний."""
        by_subject: dict[str, dict] = {}
        for event in events:
            if event.severity in ("info",):
                continue
            row = by_subject.setdefault(
                event.subject_id,
                {"subject_id": event.subject_id, "events": 0, "peak_risk": 0.0, "last_ts": 0.0},
            )
            row["events"] += 1
            row["peak_risk"] = max(row["peak_risk"], event.risk)
            row["last_ts"] = max(row["last_ts"], event.ts)
        return {"incidents": sorted(by_subject.values(), key=lambda r: -r["peak_risk"])}

    @app.get("/audit/summary")
    def summary() -> dict:
        counter = Counter((event.event, event.severity) for event in events)
        return {
            "buffered": len(events),
            "window": {
                "from": events[0].ts if events else None,
                "to": events[-1].ts if events else None,
            },
            "breakdown": [
                {"event": event, "severity": severity, "count": count}
                for (event, severity), count in counter.most_common()
            ],
        }

    @app.post("/audit/reset", status_code=204)
    def reset() -> None:
        events.clear()

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "service": SERVICE, "buffered": len(events), "ts": time.time()}

    app.include_router(metrics_router())
    return app


app = create_app()
