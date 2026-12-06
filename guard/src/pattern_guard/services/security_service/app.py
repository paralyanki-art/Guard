"""Микросервис безопасности (security-service).

Точка принятия решений (PDP) паттерна Guard. Для каждого обращения
к защищаемому приложению сервис:

1. проверяет, не находится ли субъект в списке блокировки;
2. обновляет поведенческий профиль субъекта;
3. вычисляет интегральную оценку риска извлечения обучающих данных;
4. применяет политику градуированного реагирования и возвращает решение.

Сервис не имеет доступа ни к обучающим данным, ни к параметрам модели:
он оперирует только векторами обращений и значениями отклика, что позволяет
размещать его в отдельном контуре безопасности кластера.
"""

from __future__ import annotations

import logging
import time

from fastapi import FastAPI

from pattern_guard.common.config import Settings, get_settings
from pattern_guard.common.logging import configure_logging, log_event
from pattern_guard.common.metrics import (
    ALERTS_TOTAL,
    BLOCKED_SUBJECTS,
    DECISION_LATENCY,
    RISK_FACTOR,
    RISK_SCORE,
    TRACKED_SUBJECTS,
    metrics_router,
)
from pattern_guard.common.schemas import (
    Decision,
    EvaluateRequest,
    EvaluateResponse,
    FeedbackRequest,
    GuardMode,
)
from pattern_guard.ml.dataset import normalize, to_vector
from pattern_guard.ml.model import load_reference
from pattern_guard.services.security_service.detector import (
    TIER_QUOTAS,
    ExtractionDetector,
    Policy,
    SubjectRegistry,
)

SERVICE = "security-service"


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    logger = configure_logging(SERVICE)
    app = FastAPI(title="Guard · security-service", version="1.0.0")

    detector = ExtractionDetector(load_reference(cfg.reference_path))
    registry = SubjectRegistry(cfg.window_seconds, cfg.window_max_requests)
    policy = Policy(
        degrade=cfg.risk_degrade_threshold,
        label_only=cfg.risk_label_only_threshold,
        throttle=cfg.risk_throttle_threshold,
        block=cfg.risk_block_threshold,
        block_ttl=cfg.block_ttl_seconds,
        escalation_limit=cfg.escalation_limit,
    )

    app.state.settings = cfg
    app.state.registry = registry
    app.state.detector = detector
    app.state.policy = policy

    @app.post("/security/evaluate", response_model=EvaluateResponse)
    def evaluate(request: EvaluateRequest) -> EvaluateResponse:
        started = time.perf_counter()
        now = time.time()
        profile = registry.get(request.subject_id, request.tier)

        # Шаг 1. Действующая блокировка имеет приоритет над оценкой риска.
        # В режиме наблюдения блокировки не применяются и не устанавливаются.
        if cfg.enforce and profile.is_blocked(now):
            _publish(registry, profile.peak_risk)
            return EvaluateResponse(
                decision=Decision.BLOCK,
                guard=GuardMode.NONE,
                risk=profile.peak_risk,
                factors=_empty_factors(),
                reason="субъект находится в списке блокировки",
                retry_after=int(profile.blocked_until - now) + 1,
                observed_requests=profile.total_requests,
            )

        # Шаг 2. Обновление поведенческого профиля.
        vector = normalize(to_vector(request.features))
        profile.add(vector, request.probability, now)

        # Шаг 3. Оценка риска.
        risk, factors = detector.score(profile, now)
        profile.peak_risk = max(profile.peak_risk, risk)

        # Шаг 4. Применение политики.
        quota_exceeded = registry.quota_exceeded(profile, now)
        decision, guard, reason = policy.decide(
            risk, quota_exceeded, profile.consecutive_high
        )
        # Счётчик эскалации: растёт, пока субъект получает ограничения подряд.
        if decision in (Decision.THROTTLE, Decision.BLOCK):
            profile.consecutive_high += 1
        else:
            profile.consecutive_high = 0

        # Базовый уровень огрубления применяется независимо от оценки риска.
        if guard is GuardMode.NONE and decision is Decision.ALLOW:
            baseline = GuardMode(cfg.baseline_guard)
            if baseline is not GuardMode.NONE:
                guard = baseline
                reason = f"{reason}; применён базовый уровень огрубления"

        if decision is Decision.BLOCK and cfg.enforce:
            registry.block(profile, policy.block_ttl, now)

        # Режим наблюдения: решение фиксируется в журнале, но не применяется.
        effective = decision
        effective_guard = guard
        if not cfg.enforce:
            effective, effective_guard = Decision.ALLOW, GuardMode.NONE
            reason = f"режим наблюдения, расчётное решение: {decision.value}"

        severity = _severity(decision)
        if severity != "info":
            ALERTS_TOTAL.labels(severity=severity).inc()
            log_event(
                logger,
                logging.WARNING,
                "обнаружены признаки атаки извлечения обучающих данных",
                subject_id=request.subject_id,
                risk=round(risk, 4),
                decision=decision.value,
                enforced=cfg.enforce,
                factors=factors.model_dump(),
                observed_requests=profile.total_requests,
            )

        RISK_SCORE.observe(risk)
        for name, value in factors.model_dump().items():
            RISK_FACTOR.labels(factor=name).set(value)
        DECISION_LATENCY.observe(time.perf_counter() - started)
        _publish(registry, risk)

        return EvaluateResponse(
            decision=effective,
            guard=effective_guard,
            risk=risk,
            factors=factors,
            reason=reason,
            retry_after=_retry_after(decision, cfg),
            observed_requests=profile.total_requests,
        )

    @app.post("/security/feedback", status_code=204)
    def feedback(request: FeedbackRequest) -> None:
        """Уточняет последнее наблюдение фактическим откликом модели.

        Шлюз вызывает метод после получения ответа защищаемого приложения,
        что позволяет учитывать признак boundary уже на следующем обращении.
        """
        profile = registry.get(request.subject_id, _any_tier(registry, request.subject_id))
        if profile.observations:
            profile.observations[-1].probability = request.probability

    @app.get("/security/subjects/{subject_id}")
    def subject_state(subject_id: str) -> dict:
        now = time.time()
        for profile in registry.all():
            if profile.subject_id == subject_id:
                risk, factors = detector.score(profile, now)
                return {
                    "subject_id": subject_id,
                    "tier": profile.tier.value,
                    "total_requests": profile.total_requests,
                    "window_requests": len(profile.observations),
                    "blocked": profile.is_blocked(now),
                    "blocked_for": max(0, int(profile.blocked_until - now)),
                    "risk": round(risk, 4),
                    "peak_risk": round(profile.peak_risk, 4),
                    "factors": factors.model_dump(),
                    "quota": TIER_QUOTAS[profile.tier],
                }
        return {"subject_id": subject_id, "known": False}

    @app.post("/security/subjects/{subject_id}/unblock")
    def unblock(subject_id: str) -> dict:
        released = registry.unblock(subject_id)
        _publish(registry, 0.0)
        return {"subject_id": subject_id, "unblocked": released}

    @app.post("/security/reset", status_code=204)
    def reset() -> None:
        """Очищает поведенческие профили (используется стендом эксперимента)."""
        registry.reset()
        _publish(registry, 0.0)

    @app.post("/security/baseline-guard")
    def set_baseline_guard(mode: GuardMode) -> dict:
        """Задаёт базовый уровень огрубления ответа для всех обращений."""
        cfg.baseline_guard = mode.value
        log_event(
            logger,
            logging.WARNING,
            "изменён базовый уровень огрубления ответа",
            baseline_guard=mode.value,
        )
        return {"baseline_guard": cfg.baseline_guard}

    @app.post("/security/mode")
    def set_mode(enforce: bool) -> dict:
        """Переключает режим работы механизма защиты.

        ``enforce=false`` — режим наблюдения (detection-only): риск считается
        и журналируется, но решения не применяются. Режим предусмотрен как
        штатный этап ввода механизма в эксплуатацию и используется в
        эксперименте для получения базовой линии без защиты.
        """
        cfg.enforce = enforce
        log_event(
            logger,
            logging.WARNING,
            "изменён режим работы механизма защиты",
            enforce=enforce,
        )
        return {"enforce": cfg.enforce}

    @app.get("/healthz")
    def healthz() -> dict:
        return {
            "status": "ok",
            "service": SERVICE,
            "enforce": cfg.enforce,
            "baseline_guard": cfg.baseline_guard,
        }

    app.include_router(metrics_router())
    return app


def _publish(registry: SubjectRegistry, risk: float) -> None:
    BLOCKED_SUBJECTS.set(registry.blocked_count())
    TRACKED_SUBJECTS.set(len(registry))


def _severity(decision: Decision) -> str:
    if decision is Decision.BLOCK:
        return "critical"
    if decision in (Decision.THROTTLE, Decision.LABEL_ONLY):
        return "high"
    if decision is Decision.DEGRADE:
        return "medium"
    return "info"


def _retry_after(decision: Decision, cfg: Settings) -> int | None:
    if decision is Decision.BLOCK:
        return cfg.block_ttl_seconds
    if decision is Decision.THROTTLE:
        return 60
    return None


def _empty_factors():
    from pattern_guard.common.schemas import RiskFactors

    return RiskFactors()


def _any_tier(registry: SubjectRegistry, subject_id: str):
    from pattern_guard.common.schemas import Tier

    for profile in registry.all():
        if profile.subject_id == subject_id:
            return profile.tier
    return Tier.BASIC


app = create_app()
