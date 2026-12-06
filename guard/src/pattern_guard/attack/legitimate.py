"""Генератор легитимного трафика.

Служит для оценки побочного воздействия механизма защиты: доли ложных
срабатываний (FPR) и накладных расходов по времени отклика. Запросы
порождаются из того же клиентского распределения, что и обучающий набор,
и распределяются между несколькими субъектами доступа — так же, как
в промышленной эксплуатации, где каждое подразделение-пользователь
обращается к API под собственной учётной записью.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pattern_guard.attack.client import ApiClient
from pattern_guard.common.config import Settings
from pattern_guard.common.schemas import Tier
from pattern_guard.ml.dataset import sample_legitimate


@dataclass
class LegitimateOutcome:
    requests: int = 0
    served: int = 0
    degraded: int = 0
    denied: int = 0
    throttled: int = 0
    latencies: list[float] = field(default_factory=list)
    risks: list[float] = field(default_factory=list)

    @property
    def false_positive_rate(self) -> float:
        """Доля легитимных обращений, к которым применена мера защиты."""
        if self.requests == 0:
            return 0.0
        return (self.degraded + self.denied + self.throttled) / self.requests

    @property
    def latency_p50(self) -> float:
        return float(np.percentile(self.latencies, 50)) if self.latencies else 0.0

    @property
    def latency_p95(self) -> float:
        return float(np.percentile(self.latencies, 95)) if self.latencies else 0.0

    @property
    def mean_risk(self) -> float:
        return float(np.mean(self.risks)) if self.risks else 0.0

    @property
    def max_risk(self) -> float:
        return float(np.max(self.risks)) if self.risks else 0.0


def run_legitimate_traffic(
    settings: Settings,
    n_clients: int = 5,
    requests_per_client: int = 120,
    tier: Tier = Tier.PARTNER,
    seed: int = 21,
    prefix: str = "client",
) -> LegitimateOutcome:
    """Пропускает легитимный трафик через шлюз и собирает статистику."""
    outcome = LegitimateOutcome()
    for index in range(n_clients):
        client = ApiClient(settings, subject_id=f"{prefix}-{index:02d}", tier=tier)
        try:
            vectors = sample_legitimate(requests_per_client, seed=seed + index)
            for vector in vectors:
                result = client.query(vector)
                outcome.requests += 1
                outcome.latencies.append(result.latency)
                if result.status == 200:
                    outcome.served += 1
                    outcome.risks.append(result.risk)
                    if result.decision not in ("allow", ""):
                        outcome.degraded += 1
                elif result.status == 429:
                    outcome.throttled += 1
                elif result.status == 403:
                    outcome.denied += 1
        finally:
            client.close()
    return outcome
