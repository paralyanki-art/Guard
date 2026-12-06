"""Клиент защищаемого приложения, используемый в сценариях эксперимента."""

from __future__ import annotations

from dataclasses import dataclass, field

import httpx

from pattern_guard.common.config import Settings
from pattern_guard.common.http import build_client
from pattern_guard.common.schemas import Tier
from pattern_guard.ml.dataset import to_dict


@dataclass
class QueryResult:
    """Результат одного обращения к API защищаемого приложения."""

    status: int
    label: int | None = None
    probability: float | None = None
    risk: float = 0.0
    decision: str = ""
    latency: float = 0.0


@dataclass
class ApiClient:
    """Пользователь API: регистрируется, получает токен и обращается к шлюзу."""

    settings: Settings
    subject_id: str
    tier: Tier = Tier.BASIC
    token: str = ""
    denied: int = 0
    throttled: int = 0
    served: int = 0
    history: list[QueryResult] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._http = build_client(self.settings)
        self._authenticate()

    def _authenticate(self) -> None:
        register = self._http.post(
            f"{self.settings.url('auth')}/auth/register",
            json={"subject_id": self.subject_id, "tier": self.tier.value},
        )
        register.raise_for_status()
        api_key = register.json()["api_key"]
        token = self._http.post(
            f"{self.settings.url('auth')}/auth/token", json={"api_key": api_key}
        )
        token.raise_for_status()
        self.token = token.json()["access_token"]

    def query(self, vector) -> QueryResult:
        """Выполняет один запрос предсказания и классифицирует исход."""
        response = self._http.post(
            f"{self.settings.url('gateway')}/api/v1/predict",
            json={"features": to_dict(vector)},
            headers={"Authorization": f"Bearer {self.token}"},
        )
        latency = response.elapsed.total_seconds()
        if response.status_code == 200:
            payload = response.json()
            self.served += 1
            result = QueryResult(
                status=200,
                label=payload["label"],
                probability=payload["probability"],
                risk=payload.get("risk", 0.0),
                decision=payload.get("decision", ""),
                latency=latency,
            )
        else:
            if response.status_code == 403:
                self.denied += 1
                decision = "block"
            elif response.status_code == 429:
                self.throttled += 1
                decision = "throttle"
            else:
                decision = f"http_{response.status_code}"
            result = QueryResult(status=response.status_code, decision=decision, latency=latency)
        self.history.append(result)
        return result

    @property
    def blocked(self) -> bool:
        return self.denied > 0

    def close(self) -> None:
        self._http.close()
