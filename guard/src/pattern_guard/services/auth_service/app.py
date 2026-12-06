"""Микросервис аутентификации субъектов доступа (auth-service).

Реализует идентификацию пользователей API и выпуск подписанных токенов JWT.
Класс пользователя (``tier``), помещённый в полезную нагрузку токена,
определяет квоты в сервисе безопасности. Анонимные обращения к защищаемому
приложению невозможны: без субъекта нельзя построить поведенческий профиль,
а значит нельзя и обнаружить распределённое во времени извлечение данных.
"""

from __future__ import annotations

import logging
import secrets

from fastapi import FastAPI, HTTPException

from pattern_guard.common.config import Settings, get_settings
from pattern_guard.common.logging import configure_logging, log_event
from pattern_guard.common.metrics import metrics_router
from pattern_guard.common.schemas import (
    RegisterRequest,
    RegisterResponse,
    Tier,
    TokenRequest,
    TokenResponse,
)
from pattern_guard.common.security import TokenError, issue_token, verify_token

SERVICE = "auth-service"


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    logger = configure_logging(SERVICE)
    app = FastAPI(title="Guard · auth-service", version="1.0.0")

    # Реестр субъектов: api_key -> (subject_id, tier).
    subjects: dict[str, tuple[str, Tier]] = {}
    app.state.settings = cfg
    app.state.subjects = subjects

    @app.post("/auth/register", response_model=RegisterResponse)
    def register(request: RegisterRequest) -> RegisterResponse:
        api_key = secrets.token_urlsafe(24)
        subjects[api_key] = (request.subject_id, request.tier)
        log_event(
            logger,
            logging.INFO,
            "зарегистрирован субъект доступа",
            subject_id=request.subject_id,
            tier=request.tier.value,
        )
        return RegisterResponse(
            subject_id=request.subject_id, tier=request.tier, api_key=api_key
        )

    @app.post("/auth/token", response_model=TokenResponse)
    def token(request: TokenRequest) -> TokenResponse:
        record = subjects.get(request.api_key)
        if record is None:
            log_event(logger, logging.WARNING, "попытка получения токена по неизвестному ключу")
            raise HTTPException(status_code=401, detail="неизвестный ключ доступа")
        subject_id, tier = record
        access_token, ttl = issue_token(cfg, subject_id, tier)
        return TokenResponse(access_token=access_token, expires_in=ttl)

    @app.get("/auth/introspect")
    def introspect(token: str) -> dict:
        """Проверка токена для сервисов, не имеющих доступа к секрету подписи."""
        try:
            claims = verify_token(cfg, token)
        except TokenError as exc:
            return {"active": False, "reason": str(exc)}
        return {"active": True, "subject_id": claims.sub, "tier": claims.tier.value}

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "service": SERVICE, "subjects": len(subjects)}

    app.include_router(metrics_router())
    return app


app = create_app()
