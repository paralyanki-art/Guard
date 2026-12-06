"""Контракты обмена между микросервисами паттерна (DTO)."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class Tier(str, Enum):
    """Класс пользователя API. Определяет квоты и жёсткость политики."""

    BASIC = "basic"
    PARTNER = "partner"
    INTERNAL = "internal"


class Decision(str, Enum):
    """Решение точки принятия решений (PDP) сервиса безопасности."""

    ALLOW = "allow"
    DEGRADE = "degrade"          # ответ огрубляется квантованием и шумом
    LABEL_ONLY = "label_only"    # возвращается только метка класса
    THROTTLE = "throttle"        # временный отказ (HTTP 429)
    BLOCK = "block"              # блокировка субъекта (HTTP 403)


class GuardMode(str, Enum):
    """Режим работы защитного преобразования ответа модели."""

    NONE = "none"
    QUANTIZE = "quantize"
    LABEL_ONLY = "label_only"


class RegisterRequest(BaseModel):
    subject_id: str = Field(min_length=1, max_length=64)
    tier: Tier = Tier.BASIC


class RegisterResponse(BaseModel):
    subject_id: str
    tier: Tier
    api_key: str


class TokenRequest(BaseModel):
    api_key: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "Bearer"
    expires_in: int


class Claims(BaseModel):
    """Полезная нагрузка JWT."""

    sub: str
    tier: Tier
    exp: int
    iat: int
    jti: str


def _validate_features(value: dict[str, float]) -> dict[str, float]:
    """Проверяет полноту и корректность набора признаков запроса.

    Валидация выполняется на границе сервиса: неполный или искажённый запрос
    должен отклоняться с кодом 422 и не доходить до модели. Это одновременно
    закрывает попытки нарушителя прощупать поведение приложения аномальными
    запросами и исключает искажение поведенческого профиля субъекта.
    """
    from pattern_guard.ml.dataset import FEATURE_NAMES

    missing = [name for name in FEATURE_NAMES if name not in value]
    if missing:
        raise ValueError(f"отсутствуют признаки: {', '.join(missing)}")
    unknown = [name for name in value if name not in FEATURE_NAMES]
    if unknown:
        raise ValueError(f"неизвестные признаки: {', '.join(unknown)}")
    return value


class PredictRequest(BaseModel):
    """Запрос к защищаемому приложению (скоринговой модели)."""

    features: dict[str, float]

    _check_features = field_validator("features")(_validate_features)


class PredictResponse(BaseModel):
    label: int
    probability: float | None = None
    guard: GuardMode = GuardMode.NONE
    risk: float = 0.0
    decision: Decision = Decision.ALLOW


class EvaluateRequest(BaseModel):
    """Запрос к сервису безопасности на оценку обращения."""

    subject_id: str
    tier: Tier
    features: dict[str, float]
    probability: float | None = None

    _check_features = field_validator("features")(_validate_features)


class RiskFactors(BaseModel):
    """Разложение интегральной оценки риска по частным признакам."""

    rate: float = 0.0
    ood: float = 0.0
    boundary: float = 0.0
    uniformity: float = 0.0
    probing: float = 0.0
    volume: float = 0.0


class EvaluateResponse(BaseModel):
    decision: Decision
    guard: GuardMode
    risk: float
    factors: RiskFactors
    reason: str
    retry_after: int | None = None
    observed_requests: int = 0


class FeedbackRequest(BaseModel):
    """Обратная связь от шлюза: фактический ответ модели для уточнения профиля."""

    subject_id: str
    probability: float


class AuditEvent(BaseModel):
    ts: float
    subject_id: str
    event: str
    severity: str = "info"
    decision: Decision | None = None
    risk: float = 0.0
    details: dict[str, Any] = Field(default_factory=dict)


class InternalPredictRequest(BaseModel):
    features: dict[str, float]
    guard: GuardMode = GuardMode.NONE
    noise_scale: float = 0.0
    quantization_step: float = 0.0

    _check_features = field_validator("features")(_validate_features)


class InternalPredictResponse(BaseModel):
    label: int
    probability: float | None
    raw_probability: float
