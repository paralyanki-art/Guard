"""Микросервис шлюза (api-gateway).

Точка применения решений (PEP) паттерна Guard и единственный
компонент, доступный извне периметра. Обрабатывает каждое обращение
к защищаемому приложению по следующему алгоритму:

1. проверка предъявленного токена JWT (идентификация субъекта);
2. запрос решения у сервиса безопасности (PDP);
3. применение решения: отказ, ограничение либо передача обращения модели
   с указанием режима огрубления ответа;
4. уточнение поведенческого профиля фактическим откликом модели;
5. регистрация события в сервисе аудита.

Обращение к модели вне этой цепочки невозможно: сетевые политики кластера
разрешают доступ к model-service только от шлюза.
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Header, HTTPException, Request

from pattern_guard.common.config import Settings, get_settings
from pattern_guard.common.http import build_async_client
from pattern_guard.common.logging import configure_logging, log_event
from pattern_guard.common.metrics import REQUEST_LATENCY, REQUESTS_TOTAL, metrics_router
from pattern_guard.common.schemas import (
    AuditEvent,
    Decision,
    EvaluateResponse,
    PredictRequest,
    PredictResponse,
)
from pattern_guard.common.security import TokenError, extract_bearer, verify_token

SERVICE = "api-gateway"


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    logger = configure_logging(SERVICE)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.http = build_async_client(cfg)
        try:
            yield
        finally:
            await app.state.http.aclose()

    app = FastAPI(title="Guard · api-gateway", version="1.0.0", lifespan=lifespan)
    app.state.settings = cfg

    @app.post("/api/v1/predict", response_model=PredictResponse)
    async def predict(
        request: PredictRequest,
        raw_request: Request,
        authorization: str | None = Header(default=None),
    ) -> PredictResponse:
        started = time.perf_counter()
        client: httpx.AsyncClient = raw_request.app.state.http

        # --- шаг 1: идентификация субъекта --------------------------------
        try:
            claims = verify_token(cfg, extract_bearer(authorization))
        except TokenError as exc:
            REQUESTS_TOTAL.labels(service=SERVICE, decision="unauthorized").inc()
            await _audit(
                client, cfg, AuditEvent(
                    ts=time.time(), subject_id="-", event="auth_failed",
                    severity="high", details={"reason": str(exc)},
                ),
            )
            raise HTTPException(status_code=401, detail=f"отказано в доступе: {exc}") from exc

        # --- шаг 2: запрос решения у сервиса безопасности ------------------
        verdict = await _evaluate(client, cfg, claims.sub, claims.tier.value, request.features)

        # --- шаг 3: применение решения -------------------------------------
        if verdict.decision in (Decision.BLOCK, Decision.THROTTLE):
            status = 403 if verdict.decision is Decision.BLOCK else 429
            REQUESTS_TOTAL.labels(service=SERVICE, decision=verdict.decision.value).inc()
            REQUEST_LATENCY.observe(time.perf_counter() - started)
            log_event(
                logger, logging.WARNING, "обращение отклонено механизмом защиты",
                subject_id=claims.sub, decision=verdict.decision.value,
                risk=round(verdict.risk, 4), reason=verdict.reason,
            )
            await _audit(
                client, cfg, AuditEvent(
                    ts=time.time(), subject_id=claims.sub, event="request_denied",
                    severity="critical" if verdict.decision is Decision.BLOCK else "high",
                    decision=verdict.decision, risk=verdict.risk,
                    details={"reason": verdict.reason, "factors": verdict.factors.model_dump()},
                ),
            )
            headers = {"Retry-After": str(verdict.retry_after)} if verdict.retry_after else {}
            raise HTTPException(status_code=status, detail=verdict.reason, headers=headers)

        # --- шаг 4: обращение к защищаемому приложению ----------------------
        response = await client.post(
            f"{cfg.url('model')}/internal/predict",
            json={
                "features": request.features,
                "guard": verdict.guard.value,
                "noise_scale": cfg.noise_scale,
                "quantization_step": cfg.quantization_step,
            },
        )
        response.raise_for_status()
        payload = response.json()

        # --- шаг 5: уточнение профиля и регистрация события ------------------
        await _feedback(client, cfg, claims.sub, payload["raw_probability"])
        REQUESTS_TOTAL.labels(service=SERVICE, decision=verdict.decision.value).inc()
        REQUEST_LATENCY.observe(time.perf_counter() - started)
        if verdict.decision is not Decision.ALLOW:
            await _audit(
                client, cfg, AuditEvent(
                    ts=time.time(), subject_id=claims.sub, event="response_degraded",
                    severity="medium", decision=verdict.decision, risk=verdict.risk,
                    details={"guard": verdict.guard.value, "reason": verdict.reason},
                ),
            )

        return PredictResponse(
            label=payload["label"],
            probability=payload["probability"],
            guard=verdict.guard,
            risk=round(verdict.risk, 4),
            decision=verdict.decision,
        )

    @app.get("/healthz")
    async def healthz(raw_request: Request) -> dict:
        client: httpx.AsyncClient = raw_request.app.state.http
        checks = await asyncio.gather(
            *(_ping(client, cfg.url(name)) for name in ("auth", "security", "model", "audit")),
            return_exceptions=True,
        )
        upstream = dict(zip(("auth", "security", "model", "audit"), checks, strict=True))
        healthy = all(value is True for value in upstream.values())
        return {"status": "ok" if healthy else "degraded", "service": SERVICE, "upstream": upstream}

    app.include_router(metrics_router())
    return app


async def _evaluate(
    client: httpx.AsyncClient,
    cfg: Settings,
    subject_id: str,
    tier: str,
    features: dict[str, float],
) -> EvaluateResponse:
    """Запрашивает решение PDP. При недоступности PDP применяется fail-closed."""
    try:
        response = await client.post(
            f"{cfg.url('security')}/security/evaluate",
            json={"subject_id": subject_id, "tier": tier, "features": features},
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        # Отказ точки принятия решений не должен открывать доступ к модели.
        raise HTTPException(
            status_code=503, detail="механизм защиты недоступен, обращение отклонено"
        ) from exc
    return EvaluateResponse(**response.json())


async def _feedback(
    client: httpx.AsyncClient, cfg: Settings, subject_id: str, probability: float
) -> None:
    try:
        await client.post(
            f"{cfg.url('security')}/security/feedback",
            json={"subject_id": subject_id, "probability": probability},
        )
    except httpx.HTTPError:
        pass  # уточнение профиля не является критичным для обработки запроса


async def _audit(client: httpx.AsyncClient, cfg: Settings, event: AuditEvent) -> None:
    try:
        await client.post(f"{cfg.url('audit')}/audit/events", json=event.model_dump(mode="json"))
    except httpx.HTTPError:
        pass  # недоступность аудита не блокирует обработку


async def _ping(client: httpx.AsyncClient, base_url: str) -> bool:
    try:
        response = await client.get(f"{base_url}/healthz", timeout=2.0)
        return response.status_code == 200
    except httpx.HTTPError:
        return False


app = create_app()
