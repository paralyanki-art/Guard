"""Метрики Prometheus, общие для микросервисов паттерна.

Имена метрик сгруппированы префиксом ``qg_`` (Guard), что позволяет
собирать их одним job-ом Prometheus и строить единые витрины в Grafana.
"""

from __future__ import annotations

from fastapi import APIRouter, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

REQUESTS_TOTAL = Counter(
    "qg_requests_total",
    "Количество обращений к защищаемому приложению",
    ["service", "decision"],
)

RISK_SCORE = Histogram(
    "qg_risk_score",
    "Распределение интегральной оценки риска извлечения обучающих данных",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)

RISK_FACTOR = Gauge(
    "qg_risk_factor",
    "Последнее значение частного признака риска",
    ["factor"],
)

DECISION_LATENCY = Histogram(
    "qg_decision_latency_seconds",
    "Длительность принятия решения сервисом безопасности",
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25),
)

REQUEST_LATENCY = Histogram(
    "qg_request_latency_seconds",
    "Сквозная длительность обработки запроса шлюзом",
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)

BLOCKED_SUBJECTS = Gauge(
    "qg_blocked_subjects",
    "Число субъектов, находящихся в списке блокировки",
)

ALERTS_TOTAL = Counter(
    "qg_alerts_total",
    "Количество зарегистрированных признаков атаки извлечения",
    ["severity"],
)

AUDIT_EVENTS_TOTAL = Counter(
    "qg_audit_events_total",
    "Количество событий, принятых сервисом аудита",
    ["event", "severity"],
)

TRACKED_SUBJECTS = Gauge(
    "qg_tracked_subjects",
    "Число субъектов с активным поведенческим профилем",
)


def metrics_router() -> APIRouter:
    """Отдаёт эндпоинт ``/metrics`` в формате экспозиции Prometheus."""
    router = APIRouter()

    @router.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return router
