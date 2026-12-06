"""Выпуск и проверка JWT, используемых для идентификации субъектов доступа."""

from __future__ import annotations

import time
import uuid

import jwt
from jwt.exceptions import InvalidTokenError

from pattern_guard.common.config import Settings
from pattern_guard.common.schemas import Claims, Tier


class TokenError(Exception):
    """Некорректный, просроченный или подделанный токен."""


def issue_token(settings: Settings, subject_id: str, tier: Tier) -> tuple[str, int]:
    """Выпускает подписанный JWT. Возвращает (токен, время жизни в секундах)."""
    now = int(time.time())
    payload = {
        "sub": subject_id,
        "tier": tier.value,
        "iat": now,
        "exp": now + settings.jwt_ttl_seconds,
        "jti": uuid.uuid4().hex,
    }
    token = jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)
    return token, settings.jwt_ttl_seconds


def verify_token(settings: Settings, token: str) -> Claims:
    """Проверяет подпись и срок действия токена, возвращает разобранные claims."""
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["exp", "iat", "sub"]},
        )
    except InvalidTokenError as exc:  # просрочен, подделан, повреждён
        raise TokenError(str(exc)) from exc
    return Claims(**payload)


def extract_bearer(header_value: str | None) -> str:
    """Извлекает токен из заголовка ``Authorization: Bearer <token>``."""
    if not header_value:
        raise TokenError("отсутствует заголовок Authorization")
    parts = header_value.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise TokenError("ожидается схема Bearer")
    return parts[1].strip()
