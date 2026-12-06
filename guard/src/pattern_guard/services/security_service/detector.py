"""Поведенческий детектор атаки извлечения обучающих данных.

Ядро паттерна Guard. Детектор не анализирует отдельный запрос — он
строит поведенческий профиль субъекта доступа по скользящему окну обращений
и вычисляет шесть частных признаков, каждый из которых нормирован на [0, 1]:

==========  =====================================================================
Признак     Содержательный смысл
==========  =====================================================================
rate        интенсивность обращений относительно квоты класса пользователя
ood         доля запросов вне рабочей области признаков (эталонного профиля)
boundary    доля обращений, ответ на которые лежит вблизи границы решения
uniformity  равномерность маргинальных распределений признаков в окне
probing     доля запросов, имеющих в окне аномально близкого соседа
volume      объём обращений в окне относительно бюджета извлечения модели
==========  =====================================================================

Легитимный трафик порождается плотным клиентским распределением и даёт низкие
значения ood/uniformity/probing. Атака извлечения вынуждена покрывать область
определения и зондировать границу решения, поэтому повышает их одновременно.
Интегральная оценка риска — взвешенная сумма частных признаков.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from pattern_guard.common.schemas import Decision, GuardMode, RiskFactors, Tier
from pattern_guard.ml.dataset import FEATURE_NAMES

# Квоты классов пользователей: (запросов в минуту, запросов в окне наблюдения).
TIER_QUOTAS: dict[Tier, tuple[int, int]] = {
    Tier.BASIC: (60, 300),
    Tier.PARTNER: (240, 1_200),
    Tier.INTERNAL: (1_200, 6_000),
}

# Весовые коэффициенты частных признаков. Сумма равна единице.
WEIGHTS: dict[str, float] = {
    "rate": 0.15,
    "ood": 0.22,
    "boundary": 0.15,
    "uniformity": 0.21,
    "probing": 0.12,
    "volume": 0.15,
}

MIN_OBSERVATIONS = 25          # до этого объёма поведенческие признаки не считаются
BOUNDARY_MARGIN = 0.08         # |p - 0.5| < margin => запрос зондирует границу
BOUNDARY_BASELINE = 0.12       # типичная доля пограничных ответов у легитимной популяции
PROBING_DISTANCE = 0.03        # порог близости соседних запросов (метрика L-inf)
PROBING_SCALE = 0.5            # доля сближенных запросов, отвечающая максимуму признака
OOD_SCALE = 0.10               # доля координат вне рабочей области, отвечающая максимуму
UNIFORMITY_BASELINE = 0.885    # верхняя граница энтропии легитимного трафика
UNIFORMITY_SPAN = 0.10
HISTOGRAM_BINS = 10

# Индексы непрерывных признаков. Дискретные признаки (число продуктов, наличие
# карты, признак активности) принимают 2-4 значения, их энтропия ограничена
# сверху независимо от характера трафика и лишь размывает оценку, поэтому
# признак uniformity вычисляется только по непрерывным координатам.
CONTINUOUS_FEATURES: tuple[int, ...] = (0, 1, 2, 3, 7)


@dataclass
class Observation:
    """Одно обращение субъекта: момент времени, вектор признаков, ответ модели."""

    ts: float
    vector: np.ndarray          # нормированный вектор признаков
    probability: float | None


@dataclass
class SubjectProfile:
    """Поведенческий профиль одного субъекта доступа."""

    subject_id: str
    tier: Tier
    window_seconds: int
    max_records: int
    observations: deque[Observation] = field(default_factory=deque)
    total_requests: int = 0
    blocked_until: float = 0.0
    peak_risk: float = 0.0
    consecutive_high: int = 0   # подряд идущих решений уровня «ограничение»

    def add(self, vector: np.ndarray, probability: float | None, now: float) -> None:
        self.observations.append(Observation(now, vector, probability))
        self.total_requests += 1
        self._evict(now)

    def _evict(self, now: float) -> None:
        horizon = now - self.window_seconds
        while self.observations and self.observations[0].ts < horizon:
            self.observations.popleft()
        while len(self.observations) > self.max_records:
            self.observations.popleft()

    def is_blocked(self, now: float) -> bool:
        return now < self.blocked_until

    def recent(self, seconds: float, now: float) -> int:
        horizon = now - seconds
        return sum(1 for obs in self.observations if obs.ts >= horizon)


def _factor_rate(profile: SubjectProfile, now: float) -> float:
    """Интенсивность обращений относительно квоты класса пользователя."""
    rpm_quota, _ = TIER_QUOTAS[profile.tier]
    observed_rpm = profile.recent(60.0, now)
    return min(1.0, observed_rpm / max(1.0, rpm_quota * 0.75))


def _factor_volume(profile: SubjectProfile) -> float:
    """Объём накопленных обращений относительно бюджета извлечения."""
    _, window_quota = TIER_QUOTAS[profile.tier]
    return min(1.0, len(profile.observations) / max(1.0, window_quota * 0.5))


def _factor_ood(matrix: np.ndarray, reference: dict[str, list[float]]) -> float:
    """Доля координат, вышедших за рабочую область эталонного профиля.

    Рабочая область задана 1-м и 99-м процентилями обучающей выборки, поэтому
    у легитимного трафика доля таких координат не превышает 0.01, а у перебора
    по области определения составляет около 0.12.
    """
    lo = np.asarray(reference["lo"])
    hi = np.asarray(reference["hi"])
    outside = (matrix < lo) | (matrix > hi)
    return float(min(1.0, outside.mean() / OOD_SCALE))


def _factor_boundary(probabilities: list[float | None]) -> float:
    """Доля ответов вблизи границы решения модели."""
    known = [p for p in probabilities if p is not None]
    if len(known) < MIN_OBSERVATIONS // 2:
        return 0.0
    near = sum(1 for p in known if abs(p - 0.5) < BOUNDARY_MARGIN)
    share = near / len(known)
    # Базовый уровень легитимной популяции вычитается, остаток масштабируется.
    return float(min(1.0, max(0.0, (share - BOUNDARY_BASELINE) / 0.38)))


def _factor_uniformity(matrix: np.ndarray) -> float:
    """Средняя нормированная энтропия маргинальных гистограмм признаков.

    Равномерное покрытие области определения (характерное для перебора
    в атаке извлечения) даёт энтропию, близкую к единице; клиентское
    распределение сосредоточено и даёт существенно меньшие значения.
    """
    max_entropy = math.log(HISTOGRAM_BINS)
    entropies: list[float] = []
    for column in CONTINUOUS_FEATURES:
        counts, _ = np.histogram(matrix[:, column], bins=HISTOGRAM_BINS, range=(0.0, 1.0))
        total = counts.sum()
        if total == 0:
            continue
        p = counts[counts > 0] / total
        entropies.append(float(-(p * np.log(p)).sum() / max_entropy))
    if not entropies:
        return 0.0
    mean_entropy = float(np.mean(entropies))
    return float(
        min(1.0, max(0.0, (mean_entropy - UNIFORMITY_BASELINE) / UNIFORMITY_SPAN))
    )


def _factor_probing(matrix: np.ndarray) -> float:
    """Доля запросов, имеющих в окне сколь угодно близкого соседа.

    Вычисляется доля точек, расстояние от которых до ближайшего другого
    запроса окна (метрика L-inf в нормированных координатах) меньше порога
    ``PROBING_DISTANCE``. Такие сгущения соответствуют численной оценке
    чувствительности модели (line search), применяемой при инверсии модели
    и при уточнении границы решения суррогата. Признак не зависит от порядка
    поступления запросов, поэтому не обходится их перемешиванием.
    """
    if len(matrix) < 2:
        return 0.0
    distances = np.abs(matrix[:, None, :] - matrix[None, :, :]).max(axis=2)
    np.fill_diagonal(distances, np.inf)
    close = distances.min(axis=1) < PROBING_DISTANCE
    return float(min(1.0, close.mean() / PROBING_SCALE))


class ExtractionDetector:
    """Вычисляет частные признаки и интегральную оценку риска."""

    def __init__(self, reference: dict[str, list[float]]):
        if list(reference.get("names", FEATURE_NAMES)) != list(FEATURE_NAMES):
            raise ValueError("эталонный профиль не соответствует набору признаков")
        self.reference = reference

    def score(self, profile: SubjectProfile, now: float) -> tuple[float, RiskFactors]:
        factors = RiskFactors(
            rate=_factor_rate(profile, now),
            volume=_factor_volume(profile),
        )
        if len(profile.observations) >= MIN_OBSERVATIONS:
            matrix = np.array([obs.vector for obs in profile.observations])
            factors.ood = _factor_ood(matrix, self.reference)
            factors.uniformity = _factor_uniformity(matrix)
            factors.probing = _factor_probing(matrix)
            factors.boundary = _factor_boundary([obs.probability for obs in profile.observations])
        risk = sum(WEIGHTS[name] * getattr(factors, name) for name in WEIGHTS)
        return float(min(1.0, max(0.0, risk))), factors


@dataclass
class Policy:
    """Политика градуированного реагирования (точка принятия решений).

    Помимо порогов по мгновенной оценке риска политика содержит правило
    эскалации: субъект, непрерывно получающий решения уровня «ограничение»,
    блокируется, даже если его мгновенный риск не достиг порога блокировки.
    Правило исключает ситуацию, когда нарушитель бесконечно долго работает
    в режиме ограничения, постепенно накапливая сведения о модели.
    """

    degrade: float
    label_only: float
    throttle: float
    block: float
    block_ttl: int
    escalation_limit: int = 40

    def decide(
        self, risk: float, quota_exceeded: bool, consecutive_high: int = 0
    ) -> tuple[Decision, GuardMode, str]:
        if consecutive_high >= self.escalation_limit:
            return (
                Decision.BLOCK,
                GuardMode.NONE,
                "устойчивое нарушение ограничений при непрерывных обращениях",
            )
        if quota_exceeded:
            return Decision.THROTTLE, GuardMode.NONE, "исчерпана квота класса пользователя"
        if risk >= self.block:
            return Decision.BLOCK, GuardMode.NONE, "устойчивый признак извлечения обучающих данных"
        if risk >= self.throttle:
            return Decision.THROTTLE, GuardMode.NONE, "высокий риск извлечения, обращения ограничены"
        if risk >= self.label_only:
            return Decision.LABEL_ONLY, GuardMode.LABEL_ONLY, "ответ сведён к метке класса"
        if risk >= self.degrade:
            return Decision.DEGRADE, GuardMode.QUANTIZE, "ответ огрублён квантованием и шумом"
        return Decision.ALLOW, GuardMode.NONE, "штатное обращение"


class SubjectRegistry:
    """Хранилище поведенческих профилей субъектов доступа.

    Реализовано как in-memory хранилище с вытеснением по времени. В кластере
    заменяется на общее хранилище (Redis) без изменения интерфейса — сервис
    безопасности при этом остаётся горизонтально масштабируемым.
    """

    def __init__(self, window_seconds: int, max_records: int):
        self.window_seconds = window_seconds
        self.max_records = max_records
        self._profiles: dict[str, SubjectProfile] = {}

    def get(self, subject_id: str, tier: Tier) -> SubjectProfile:
        profile = self._profiles.get(subject_id)
        if profile is None:
            profile = SubjectProfile(
                subject_id=subject_id,
                tier=tier,
                window_seconds=self.window_seconds,
                max_records=self.max_records,
            )
            self._profiles[subject_id] = profile
        profile.tier = tier
        return profile

    def block(self, profile: SubjectProfile, ttl: int, now: float | None = None) -> None:
        profile.blocked_until = (now or time.time()) + ttl

    def unblock(self, subject_id: str) -> bool:
        """Снимает блокировку и сбрасывает накопленный профиль субъекта.

        Административное разблокирование означает, что инцидент разобран,
        поэтому история обращений, счётчик эскалации и пиковая оценка риска
        обнуляются. Иначе субъект был бы заблокирован повторно первым же
        обращением — по ранее накопленному окну наблюдений.
        """
        profile = self._profiles.get(subject_id)
        if profile is None:
            return False
        profile.blocked_until = 0.0
        profile.consecutive_high = 0
        profile.peak_risk = 0.0
        profile.observations.clear()
        return True

    def blocked_count(self, now: float | None = None) -> int:
        moment = now or time.time()
        return sum(1 for p in self._profiles.values() if p.is_blocked(moment))

    def quota_exceeded(self, profile: SubjectProfile, now: float) -> bool:
        rpm_quota, window_quota = TIER_QUOTAS[profile.tier]
        return profile.recent(60.0, now) > rpm_quota or len(profile.observations) > window_quota

    def __len__(self) -> int:
        return len(self._profiles)

    def all(self) -> list[SubjectProfile]:
        return list(self._profiles.values())

    def reset(self) -> None:
        self._profiles.clear()
