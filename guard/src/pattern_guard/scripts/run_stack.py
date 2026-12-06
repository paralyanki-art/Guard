"""Локальный запуск всех микросервисов паттерна (``qg-stack``).

Каждый микросервис поднимается отдельным сервером uvicorn в собственном
потоке на собственном порту. Такая схема воспроизводит сетевое взаимодействие
компонентов, как при развёртывании в кластере, но не требует установленных
Docker и Kubernetes — это позволяет выполнить эксперимент на обычной
рабочей станции или на виртуальной машине.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import httpx
import uvicorn
from fastapi import FastAPI

from pattern_guard.common.config import Settings, get_settings
from pattern_guard.services.audit_service.app import create_app as create_audit
from pattern_guard.services.auth_service.app import create_app as create_auth
from pattern_guard.services.gateway.app import create_app as create_gateway
from pattern_guard.services.model_service.app import create_app as create_model
from pattern_guard.services.security_service.app import create_app as create_security

# Имя микросервиса, фабрика приложения и ключ его сетевых настроек.
# Приложения создаются фабриками с явной передачей объекта настроек:
# это позволяет поднять стенд на произвольных портах (например, в тестах),
# не полагаясь на глобальную конфигурацию, считанную при импорте модуля.
SERVICES: tuple[tuple[str, Callable[[Settings], FastAPI], str], ...] = (
    ("auth-service", create_auth, "auth"),
    ("security-service", create_security, "security"),
    ("model-service", create_model, "model"),
    ("audit-service", create_audit, "audit"),
    ("api-gateway", create_gateway, "gateway"),
)


class ServiceStack:
    """Управляет жизненным циклом набора микросервисов."""

    def __init__(self, settings: Settings | None = None, log_level: str = "warning"):
        self.settings = settings or get_settings()
        self.log_level = log_level
        self._servers: list[uvicorn.Server] = []
        self._threads: list[threading.Thread] = []

    def start(self, wait_timeout: float = 40.0) -> None:
        for name, factory, key in SERVICES:
            config = uvicorn.Config(
                factory(self.settings),
                host=getattr(self.settings, f"{key}_host"),
                port=getattr(self.settings, f"{key}_port"),
                log_level=self.log_level,
                access_log=False,
                http="h11",
            )
            server = uvicorn.Server(config)
            thread = threading.Thread(target=server.run, name=name, daemon=True)
            thread.start()
            self._servers.append(server)
            self._threads.append(thread)
        self._await_ready(wait_timeout)

    def _await_ready(self, timeout: float) -> None:
        deadline = time.time() + timeout
        pending = {key for _, _, key in SERVICES}
        while pending and time.time() < deadline:
            for key in list(pending):
                try:
                    response = httpx.get(f"{self.settings.url(key)}/healthz", timeout=1.5)
                    if response.status_code == 200:
                        pending.discard(key)
                except httpx.HTTPError:
                    continue
            if pending:
                time.sleep(0.3)
        if pending:
            raise RuntimeError(f"микросервисы не поднялись: {', '.join(sorted(pending))}")

    def stop(self) -> None:
        for server in self._servers:
            server.should_exit = True
        for thread in self._threads:
            thread.join(timeout=10.0)
        self._servers.clear()
        self._threads.clear()

    def __enter__(self) -> "ServiceStack":
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()


def main() -> None:
    settings = get_settings()
    stack = ServiceStack(settings, log_level="info")
    stack.start()
    print("Паттерн Guard запущен:")
    for name, _, key in SERVICES:
        print(f"  {name:<18} {settings.url(key)}")
    print(f"\n  Swagger шлюза:  {settings.url('gateway')}/docs")
    print(f"  Метрики шлюза:  {settings.url('gateway')}/metrics")
    print("\nОстановка — Ctrl+C")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nостановка микросервисов...")
        stack.stop()


if __name__ == "__main__":
    main()
