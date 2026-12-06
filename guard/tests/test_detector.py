"""Тесты поведенческого детектора и политики реагирования."""

from __future__ import annotations

import numpy as np
import pytest

from pattern_guard.common.schemas import Decision, GuardMode, Tier
from pattern_guard.ml.dataset import normalize, sample_legitimate
from pattern_guard.ml.model import load_reference
from pattern_guard.services.security_service.detector import (
    ExtractionDetector,
    Policy,
    SubjectProfile,
    SubjectRegistry,
    _factor_ood,
    _factor_probing,
    _factor_uniformity,
)
from pattern_guard.attack.extraction import _line_probe, _uniform_probe


@pytest.fixture(scope="module")
def reference() -> dict:
    return load_reference("artifacts/reference.json")


@pytest.fixture(scope="module")
def detector(reference: dict) -> ExtractionDetector:
    return ExtractionDetector(reference)


def _legit_matrix(n: int = 200, seed: int = 5) -> np.ndarray:
    return np.array([normalize(v) for v in sample_legitimate(n, seed=seed)])


def _uniform_matrix(n: int = 200, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([normalize(_uniform_probe(rng)) for _ in range(n)])


def _line_matrix(n: int = 200, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = _uniform_probe(rng)
    rows = []
    for _ in range(n):
        base = _line_probe(base, rng)
        rows.append(normalize(base))
    return np.array(rows)


class TestFactors:
    """Частные признаки должны разделять легитимный трафик и зондирование."""

    def test_ood_separates_traffic(self, reference: dict) -> None:
        legit = _factor_ood(_legit_matrix(), reference)
        probe = _factor_ood(_uniform_matrix(), reference)
        assert legit < 0.2
        assert probe > 0.8
        assert probe > legit

    def test_uniformity_separates_traffic(self) -> None:
        legit = _factor_uniformity(_legit_matrix())
        probe = _factor_uniformity(_uniform_matrix())
        assert legit < 0.3
        assert probe > 0.9

    def test_probing_detects_line_search(self) -> None:
        assert _factor_probing(_legit_matrix()) < 0.1
        assert _factor_probing(_line_matrix()) > 0.8

    def test_probing_is_order_independent(self) -> None:
        """Перемешивание запросов не должно скрывать одномерный поиск."""
        matrix = _line_matrix()
        shuffled = matrix[np.random.default_rng(1).permutation(len(matrix))]
        assert _factor_probing(matrix) == pytest.approx(_factor_probing(shuffled))

    def test_factors_are_normalised(self, reference: dict) -> None:
        for matrix in (_legit_matrix(), _uniform_matrix(), _line_matrix()):
            assert 0.0 <= _factor_ood(matrix, reference) <= 1.0
            assert 0.0 <= _factor_uniformity(matrix) <= 1.0
            assert 0.0 <= _factor_probing(matrix) <= 1.0


class TestRiskScore:
    def _profile(self, vectors: np.ndarray, now: float, tier: Tier = Tier.PARTNER) -> SubjectProfile:
        profile = SubjectProfile("s", tier, window_seconds=300, max_records=400)
        model_like = np.linspace(0.05, 0.95, len(vectors))
        for index, vector in enumerate(vectors):
            profile.add(vector, float(model_like[index]), now - len(vectors) + index)
        return profile

    def test_legitimate_traffic_has_low_risk(self, detector: ExtractionDetector) -> None:
        now = 1_000_000.0
        risk, _ = detector.score(self._profile(_legit_matrix(150), now), now)
        assert risk < 0.35, "легитимный трафик не должен достигать порога огрубления"

    def test_extraction_traffic_has_high_risk(self, detector: ExtractionDetector) -> None:
        now = 1_000_000.0
        risk, factors = detector.score(self._profile(_uniform_matrix(300), now), now)
        assert risk > 0.5
        assert factors.ood > 0.8
        assert factors.uniformity > 0.8

    def test_short_history_does_not_trigger(self, detector: ExtractionDetector) -> None:
        """До накопления минимального числа обращений признаки не считаются."""
        now = 1_000_000.0
        risk, factors = detector.score(self._profile(_uniform_matrix(5), now), now)
        assert factors.ood == 0.0
        assert factors.uniformity == 0.0
        assert risk < 0.35


class TestPolicy:
    def _policy(self, escalation_limit: int = 40) -> Policy:
        return Policy(
            degrade=0.35,
            label_only=0.50,
            throttle=0.65,
            block=0.80,
            block_ttl=3600,
            escalation_limit=escalation_limit,
        )

    @pytest.mark.parametrize(
        ("risk", "expected"),
        [
            (0.10, Decision.ALLOW),
            (0.40, Decision.DEGRADE),
            (0.55, Decision.LABEL_ONLY),
            (0.70, Decision.THROTTLE),
            (0.95, Decision.BLOCK),
        ],
    )
    def test_graduated_response(self, risk: float, expected: Decision) -> None:
        decision, _, _ = self._policy().decide(risk, quota_exceeded=False)
        assert decision is expected

    def test_quota_overrides_low_risk(self) -> None:
        decision, guard, _ = self._policy().decide(0.05, quota_exceeded=True)
        assert decision is Decision.THROTTLE
        assert guard is GuardMode.NONE

    def test_escalation_leads_to_block(self) -> None:
        """Непрерывное ограничение должно завершаться блокировкой субъекта."""
        policy = self._policy(escalation_limit=10)
        assert policy.decide(0.70, False, consecutive_high=9)[0] is Decision.THROTTLE
        assert policy.decide(0.70, False, consecutive_high=10)[0] is Decision.BLOCK


class TestRegistry:
    def test_quota_is_enforced_per_tier(self) -> None:
        registry = SubjectRegistry(window_seconds=300, max_records=400)
        now = 1_000_000.0
        profile = registry.get("basic-subject", Tier.BASIC)
        vector = np.zeros(8)
        for index in range(61):
            profile.add(vector, 0.5, now - 30 + index * 0.1)
        assert registry.quota_exceeded(profile, now) is True

    def test_block_and_unblock(self) -> None:
        registry = SubjectRegistry(window_seconds=300, max_records=400)
        profile = registry.get("s", Tier.BASIC)
        registry.block(profile, ttl=60)
        assert profile.is_blocked(__import__("time").time()) is True
        assert registry.blocked_count() == 1
        assert registry.unblock("s") is True
        assert registry.blocked_count() == 0

    def test_window_evicts_old_observations(self) -> None:
        registry = SubjectRegistry(window_seconds=10, max_records=400)
        profile = registry.get("s", Tier.BASIC)
        now = 1_000_000.0
        profile.add(np.zeros(8), 0.5, now - 100)   # старее окна
        profile.add(np.zeros(8), 0.5, now)
        assert len(profile.observations) == 1
        assert profile.total_requests == 2
