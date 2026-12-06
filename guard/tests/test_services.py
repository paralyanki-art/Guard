"""Тесты микросервисов: огрубление ответа, аутентификация, аудит."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from pattern_guard.common.config import Settings
from pattern_guard.common.schemas import GuardMode, Tier
from pattern_guard.common.security import TokenError, extract_bearer, issue_token, verify_token
from pattern_guard.ml.dataset import sample_legitimate, to_dict
from pattern_guard.services.audit_service.app import create_app as create_audit
from pattern_guard.services.auth_service.app import create_app as create_auth
from pattern_guard.services.model_service.app import create_app as create_model
from pattern_guard.services.model_service.guard import apply_guard
from pattern_guard.services.security_service.app import create_app as create_security


@pytest.fixture(scope="module")
def settings() -> Settings:
    return Settings(jwt_secret="unit-test-secret")


class TestOutputGuard:
    def test_none_returns_exact_probability(self) -> None:
        label, probability = apply_guard(0.7314, GuardMode.NONE)
        assert label == 1
        assert probability == pytest.approx(0.7314)

    def test_label_only_hides_probability(self) -> None:
        label, probability = apply_guard(0.7314, GuardMode.LABEL_ONLY)
        assert label == 1
        assert probability is None

    def test_quantize_coarsens_probability(self) -> None:
        rng = np.random.default_rng(0)
        _, probability = apply_guard(0.7314, GuardMode.QUANTIZE, 0.1, 0.05, rng)
        assert probability is not None
        assert probability == pytest.approx(round(probability / 0.1) * 0.1, abs=1e-9)
        assert abs(probability - 0.7314) < 0.3

    def test_label_is_computed_from_the_original_probability(self) -> None:
        """Огрубление не должно искажать решение для добросовестного клиента."""
        rng = np.random.default_rng(0)
        for value in (0.02, 0.49, 0.51, 0.98):
            label, _ = apply_guard(value, GuardMode.QUANTIZE, 0.2, 0.15, rng)
            assert label == int(value >= 0.5)

    def test_quantized_values_stay_in_range(self) -> None:
        rng = np.random.default_rng(1)
        for value in np.linspace(0.0, 1.0, 25):
            _, probability = apply_guard(float(value), GuardMode.QUANTIZE, 0.1, 0.2, rng)
            assert probability is not None
            assert 0.0 <= probability <= 1.0


class TestTokens:
    def test_roundtrip(self, settings: Settings) -> None:
        token, ttl = issue_token(settings, "subject-1", Tier.PARTNER)
        claims = verify_token(settings, token)
        assert claims.sub == "subject-1"
        assert claims.tier is Tier.PARTNER
        assert ttl == settings.jwt_ttl_seconds

    def test_tampered_token_is_rejected(self, settings: Settings) -> None:
        token, _ = issue_token(settings, "subject-1", Tier.BASIC)
        head, payload, signature = token.split(".")
        with pytest.raises(TokenError):
            verify_token(settings, f"{head}.{payload}.{signature[:-2]}xx")

    def test_token_signed_with_other_key_is_rejected(self, settings: Settings) -> None:
        other = Settings(jwt_secret="another-secret")
        token, _ = issue_token(other, "subject-1", Tier.INTERNAL)
        with pytest.raises(TokenError):
            verify_token(settings, token)

    @pytest.mark.parametrize("header", [None, "", "Basic abc", "Bearer"])
    def test_malformed_authorization_header(self, header: str | None) -> None:
        with pytest.raises(TokenError):
            extract_bearer(header)


class TestAuthService:
    def test_register_then_issue_token(self, settings: Settings) -> None:
        with TestClient(create_auth(settings)) as client:
            registered = client.post(
                "/auth/register", json={"subject_id": "bank-crm", "tier": "partner"}
            )
            assert registered.status_code == 200
            api_key = registered.json()["api_key"]

            issued = client.post("/auth/token", json={"api_key": api_key})
            assert issued.status_code == 200
            token = issued.json()["access_token"]

            introspected = client.get("/auth/introspect", params={"token": token})
            assert introspected.json() == {
                "active": True,
                "subject_id": "bank-crm",
                "tier": "partner",
            }

    def test_unknown_key_is_rejected(self, settings: Settings) -> None:
        with TestClient(create_auth(settings)) as client:
            assert client.post("/auth/token", json={"api_key": "nope"}).status_code == 401


class TestModelService:
    def test_predict_applies_requested_guard(self, settings: Settings) -> None:
        features = to_dict(sample_legitimate(1, seed=11)[0])
        with TestClient(create_model(settings)) as client:
            plain = client.post(
                "/internal/predict", json={"features": features, "guard": "none"}
            ).json()
            hidden = client.post(
                "/internal/predict", json={"features": features, "guard": "label_only"}
            ).json()

        assert plain["probability"] == pytest.approx(plain["raw_probability"])
        assert hidden["probability"] is None
        assert hidden["label"] == plain["label"]

    def test_model_info_does_not_disclose_parameters(self, settings: Settings) -> None:
        with TestClient(create_model(settings)) as client:
            info = client.get("/internal/model-info").json()
        assert set(info) == {"features", "accuracy", "roc_auc", "train_size"}

    def test_missing_feature_is_rejected(self, settings: Settings) -> None:
        with TestClient(create_model(settings)) as client:
            response = client.post(
                "/internal/predict", json={"features": {"age": 30.0}, "guard": "none"}
            )
        assert response.status_code >= 400


class TestSecurityService:
    def test_legitimate_traffic_is_allowed(self, settings: Settings) -> None:
        with TestClient(create_security(settings)) as client:
            client.post("/security/reset")
            last = {}
            for vector in sample_legitimate(60, seed=17):
                last = client.post(
                    "/security/evaluate",
                    json={
                        "subject_id": "crm",
                        "tier": "partner",
                        "features": to_dict(vector),
                    },
                ).json()
        assert last["decision"] == "allow"
        assert last["risk"] < settings.risk_degrade_threshold

    def test_observation_mode_never_denies(self, settings: Settings) -> None:
        """В режиме наблюдения решения журналируются, но не применяются."""
        from pattern_guard.attack.extraction import _uniform_probe

        rng = np.random.default_rng(3)
        with TestClient(create_security(Settings(jwt_secret="x", enforce=False))) as client:
            decisions = set()
            for _ in range(120):
                decisions.add(
                    client.post(
                        "/security/evaluate",
                        json={
                            "subject_id": "probe",
                            "tier": "partner",
                            "features": to_dict(_uniform_probe(rng)),
                        },
                    ).json()["decision"]
                )
        assert decisions == {"allow"}

    def test_blocked_subject_can_be_released(self, settings: Settings) -> None:
        from pattern_guard.attack.extraction import _uniform_probe

        rng = np.random.default_rng(4)
        with TestClient(create_security(settings)) as client:
            client.post("/security/reset")
            for _ in range(400):
                client.post(
                    "/security/evaluate",
                    json={
                        "subject_id": "adversary",
                        "tier": "basic",
                        "features": to_dict(_uniform_probe(rng)),
                    },
                )
            state = client.get("/security/subjects/adversary").json()
            assert state["blocked"] is True

            client.post("/security/subjects/adversary/unblock")
            assert client.get("/security/subjects/adversary").json()["blocked"] is False


class TestAuditService:
    def test_events_are_stored_and_aggregated(self, settings: Settings) -> None:
        with TestClient(create_audit(settings)) as client:
            client.post("/audit/reset")
            for index in range(5):
                client.post(
                    "/audit/events",
                    json={
                        "ts": 1_700_000_000.0 + index,
                        "subject_id": "adversary",
                        "event": "request_denied",
                        "severity": "critical",
                        "risk": 0.9,
                        "details": {},
                    },
                )
            assert client.get("/audit/events").json()["total"] == 5
            incidents = client.get("/audit/incidents").json()["incidents"]
            assert incidents[0]["subject_id"] == "adversary"
            assert incidents[0]["events"] == 5
            assert client.get("/audit/summary").json()["buffered"] == 5

    def test_filtering_by_subject(self, settings: Settings) -> None:
        with TestClient(create_audit(settings)) as client:
            client.post("/audit/reset")
            for subject in ("a", "b"):
                client.post(
                    "/audit/events",
                    json={
                        "ts": 1.0,
                        "subject_id": subject,
                        "event": "response_degraded",
                        "severity": "medium",
                        "risk": 0.4,
                        "details": {},
                    },
                )
            assert client.get("/audit/events", params={"subject_id": "a"}).json()["total"] == 1
