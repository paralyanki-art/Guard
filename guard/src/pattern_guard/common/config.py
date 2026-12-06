"""Конфигурация паттерна Guard.

Все параметры читаются из переменных окружения с префиксом ``QG_``,
что позволяет переопределять их в docker-compose и в манифестах Kubernetes
(ConfigMap/Secret) без пересборки образов.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Единый объект настроек для всех микросервисов паттерна."""

    model_config = SettingsConfigDict(env_prefix="QG_", extra="ignore")

    # --- сетевые адреса микросервисов -------------------------------------
    gateway_host: str = "127.0.0.1"
    gateway_port: int = 8080
    auth_host: str = "127.0.0.1"
    auth_port: int = 8081
    security_host: str = "127.0.0.1"
    security_port: int = 8082
    model_host: str = "127.0.0.1"
    model_port: int = 8083
    audit_host: str = "127.0.0.1"
    audit_port: int = 8084

    auth_url: str = ""
    security_url: str = ""
    model_url: str = ""
    audit_url: str = ""

    # --- аутентификация ----------------------------------------------------
    # Значение по умолчанию пригодно только для стенда: в кластере секрет
    # передаётся через объект Secret.
    jwt_secret: str = "qg-development-secret-please-replace-32b"
    jwt_algorithm: str = "HS256"
    jwt_ttl_seconds: int = 3600

    # --- режим работы механизма защиты -------------------------------------
    # enforce=False переводит сервис безопасности в режим наблюдения:
    # риск считается и журналируется, но решения не применяются.
    # Используется для получения базовой линии в эксперименте.
    enforce: bool = True

    # --- пороги принятия решений ----
    risk_degrade_threshold: float = 0.35
    risk_label_only_threshold: float = 0.50
    risk_throttle_threshold: float = 0.65
    risk_block_threshold: float = 0.80

    block_ttl_seconds: int = 3600
    # Число подряд идущих решений уровня «ограничение» до блокировки субъекта.
    escalation_limit: int = 40
    window_seconds: int = 300
    window_max_requests: int = 400

    # --- параметры огрубления ответа ---------------------------------------
    quantization_step: float = 0.10
    noise_scale: float = 0.05

    # Базовый (всегда применяемый) уровень огрубления ответа. Значение
    # "none" отключает его; "quantize" включает постоянное квантование
    # с шумом даже для обращений с низкой оценкой риска. Служит защитой
    # от скрытных атак, не повышающих поведенческий риск.
    baseline_guard: str = "none"

    # --- прочее ------------------------------------------------------------
    model_path: str = "artifacts/model.joblib"
    reference_path: str = "artifacts/reference.json"
    random_seed: int = 42
    http_timeout: float = 10.0
    # Постоянные HTTP-соединения между микросервисами (см. common/http.py).
    http_keepalive: bool = False

    def url(self, service: str) -> str:
        """Базовый URL микросервиса: явное значение из ENV либо host:port."""
        explicit = getattr(self, f"{service}_url", "")
        if explicit:
            return explicit.rstrip("/")
        host = getattr(self, f"{service}_host")
        port = getattr(self, f"{service}_port")
        return f"http://{host}:{port}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    """Сбрасывает кеш настроек (нужно тестам и экспериментальному стенду)."""
    get_settings.cache_clear()
