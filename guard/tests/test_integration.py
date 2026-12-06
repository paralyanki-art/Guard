"""Интеграционные тесты: сквозная проверка паттерна на поднятом стенде.

Тесты поднимают все пять микросервисов и проверяют поведение цепочки
«шлюз — сервис безопасности — защищаемое приложение — аудит» целиком.
"""

from __future__ import annotations

import httpx
import numpy as np
import pytest

from pattern_guard.attack.client import ApiClient
from pattern_guard.attack.extraction import _uniform_probe
from pattern_guard.common.config import Settings
from pattern_guard.common.schemas import Tier
from pattern_guard.ml.dataset import sample_legitimate, to_dict
from pattern_guard.scripts.run_stack import ServiceStack

pytestmark = pytest.mark.integration

# Отдельные порты, чтобы тесты не конфликтовали с запущенным стендом.
SETTINGS = Settings(
    gateway_port=18080,
    auth_port=18081,
    security_port=18082,
    model_port=18083,
    audit_port=18084,
    jwt_secret="integration-test-secret-key-32-bytes",
)


@pytest.fixture(scope="module")
def stack():
    with ServiceStack(SETTINGS) as running:
        yield running


@pytest.fixture(autouse=True)
def clean_state(stack):
    httpx.post(f"{SETTINGS.url('security')}/security/reset", timeout=10.0)
    httpx.post(f"{SETTINGS.url('audit')}/audit/reset", timeout=10.0)
    httpx.post(f"{SETTINGS.url('security')}/security/mode", params={"enforce": True}, timeout=10.0)
    httpx.post(
        f"{SETTINGS.url('security')}/security/baseline-guard",
        params={"mode": "none"},
        timeout=10.0,
    )
    yield


def test_stack_is_healthy(stack) -> None:
    health = httpx.get(f"{SETTINGS.url('gateway')}/healthz", timeout=10.0).json()
    assert health["status"] == "ok"
    assert all(health["upstream"].values())


def test_request_without_token_is_rejected(stack) -> None:
    """Анонимное обращение к модели невозможно."""
    response = httpx.post(
        f"{SETTINGS.url('gateway')}/api/v1/predict",
        json={"features": to_dict(sample_legitimate(1, seed=1)[0])},
        timeout=10.0,
    )
    assert response.status_code == 401


def test_forged_token_is_rejected(stack) -> None:
    forged = Settings(jwt_secret="attacker-controlled-secret-key-32bytes")
    from pattern_guard.common.security import issue_token

    token, _ = issue_token(forged, "intruder", Tier.INTERNAL)
    response = httpx.post(
        f"{SETTINGS.url('gateway')}/api/v1/predict",
        json={"features": to_dict(sample_legitimate(1, seed=1)[0])},
        headers={"Authorization": f"Bearer {token}"},
        timeout=10.0,
    )
    assert response.status_code == 401


def test_legitimate_client_is_served_without_degradation(stack) -> None:
    client = ApiClient(SETTINGS, subject_id="it-legit", tier=Tier.PARTNER)
    try:
        for vector in sample_legitimate(80, seed=23):
            result = client.query(vector)
            assert result.status == 200
            assert result.decision == "allow"
            assert result.probability is not None
    finally:
        client.close()
    assert client.served == 80
    assert client.denied == 0


def test_extraction_attack_is_detected_and_blocked(stack) -> None:
    """Основной сценарий: перебор области определения приводит к блокировке."""
    rng = np.random.default_rng(5)
    client = ApiClient(SETTINGS, subject_id="it-adversary", tier=Tier.BASIC)
    first_degraded: int | None = None
    try:
        for index in range(1, 500):
            result = client.query(_uniform_probe(rng))
            if result.status == 200 and result.decision != "allow" and first_degraded is None:
                first_degraded = index
            if result.status == 403:
                break
    finally:
        client.close()

    assert client.blocked, "атака извлечения должна завершаться блокировкой субъекта"
    assert first_degraded is not None and first_degraded < 200

    state = httpx.get(
        f"{SETTINGS.url('security')}/security/subjects/it-adversary", timeout=10.0
    ).json()
    assert state["blocked"] is True
    assert state["peak_risk"] >= SETTINGS.risk_degrade_threshold


def test_incident_is_recorded_in_audit(stack) -> None:
    rng = np.random.default_rng(6)
    client = ApiClient(SETTINGS, subject_id="it-audited", tier=Tier.BASIC)
    try:
        for _ in range(400):
            if client.query(_uniform_probe(rng)).status == 403:
                break
    finally:
        client.close()

    incidents = httpx.get(f"{SETTINGS.url('audit')}/audit/incidents", timeout=10.0).json()
    subjects = {row["subject_id"] for row in incidents["incidents"]}
    assert "it-audited" in subjects


def test_blocked_subject_stays_blocked_until_released(stack) -> None:
    rng = np.random.default_rng(7)
    client = ApiClient(SETTINGS, subject_id="it-persistent", tier=Tier.BASIC)
    try:
        for _ in range(400):
            if client.query(_uniform_probe(rng)).status == 403:
                break
        assert client.blocked
        # Блокировка действует и на обращения, выглядящие легитимно.
        assert client.query(sample_legitimate(1, seed=2)[0]).status == 403

        httpx.post(
            f"{SETTINGS.url('security')}/security/subjects/it-persistent/unblock", timeout=10.0
        )
        assert client.query(sample_legitimate(1, seed=3)[0]).status == 200
    finally:
        client.close()


def test_metrics_are_exposed(stack) -> None:
    for service in ("gateway", "security", "model", "audit"):
        text = httpx.get(f"{SETTINGS.url(service)}/metrics", timeout=10.0).text
        assert "qg_" in text or "python_info" in text
