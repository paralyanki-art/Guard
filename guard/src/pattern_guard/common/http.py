"""Фабрики HTTP-клиентов для межсервисного взаимодействия.

Поведение пула соединений вынесено в настройку ``QG_HTTP_KEEPALIVE``.
В кластере Linux постоянные соединения снижают задержку и включаются
(``QG_HTTP_KEEPALIVE=true``). На локальном стенде под Windows повторное
использование соединений через интерфейс обратной петли приводит к
принудительному разрыву со стороны сервера (WinError 10054), поэтому
по умолчанию пул отключён: каждый запрос выполняется по новому соединению.
Выбор режима влияет только на транспорт и не меняет логику паттерна.
"""

from __future__ import annotations

import httpx

from pattern_guard.common.config import Settings


def _limits(settings: Settings) -> httpx.Limits:
    if settings.http_keepalive:
        return httpx.Limits(max_keepalive_connections=20, max_connections=100)
    return httpx.Limits(max_keepalive_connections=0, max_connections=100)


def build_client(settings: Settings) -> httpx.Client:
    return httpx.Client(timeout=settings.http_timeout, limits=_limits(settings))


def build_async_client(settings: Settings) -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=settings.http_timeout, limits=_limits(settings))
