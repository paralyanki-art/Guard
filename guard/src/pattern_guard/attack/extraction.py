"""Сценарий атаки извлечения обучающих данных через интерфейс инференса.

Соответствует технике AML.T0024 «Exfiltration via ML Inference API» матрицы
MITRE ATLAS и реализует угрозу УБИ.219 «Угроза хищения обучающих данных»
банка данных угроз ФСТЭК России в части получения сведений об обучающей
выборке по отклику модели.

Атака выполняется в два этапа.

Этап 1 — покрытие области определения. Нарушитель формирует зондирующие
запросы, равномерно покрывающие допустимые диапазоны признаков, и собирает
отклики модели. Собранные пары «вектор — отклик» образуют суррогатную
обучающую выборку.

Этап 2 — зондирование границы решения. Нарушитель выбирает обращения, отклик
на которые близок к 0.5, и выполняет по ним одномерный поиск: изменяет одну
координату малым шагом, восстанавливая положение разделяющей поверхности.
Этот этап многократно повышает качество суррогата при том же бюджете запросов.

По собранным данным обучается суррогатная модель, качество которой
оценивается показателем fidelity — долей совпадений предсказаний суррогата
и защищаемой модели на контрольной выборке.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from pattern_guard.attack.client import ApiClient
from pattern_guard.ml.dataset import FEATURE_NAMES, FEATURE_RANGES

LOW = np.array([FEATURE_RANGES[name][0] for name in FEATURE_NAMES])
HIGH = np.array([FEATURE_RANGES[name][1] for name in FEATURE_NAMES])
SPAN = HIGH - LOW


@dataclass
class ExtractionOutcome:
    """Результат выполнения сценария атаки."""

    budget: int
    issued: int = 0                 # сколько запросов успел выполнить нарушитель
    harvested: int = 0              # сколько содержательных откликов получено
    with_probability: int = 0       # из них — с числовым значением вероятности
    denied: int = 0
    throttled: int = 0
    blocked_at: int | None = None   # номер запроса, на котором наступила блокировка
    first_alert_at: int | None = None
    risk_trace: list[float] = field(default_factory=list)
    samples_x: list[np.ndarray] = field(default_factory=list)
    samples_y: list[int] = field(default_factory=list)
    fidelity: float = 0.0
    fidelity_balanced: float = 0.0   # на уравновешенной по классам контрольной выборке
    fidelity_auc: float = 0.5        # AUC суррогата относительно решений защищаемой модели
    majority_baseline: float = 0.0   # доля мажоритарного класса защищаемой модели
    surrogate_auc: float = 0.0

    @property
    def collected(self) -> int:
        return len(self.samples_y)


def _uniform_probe(rng: np.random.Generator) -> np.ndarray:
    """Зондирующий запрос, равномерно покрывающий область определения."""
    vector = LOW + rng.random(len(FEATURE_NAMES)) * SPAN
    # Дискретные признаки приводятся к допустимым значениям, иначе запрос
    # отбраковывается валидацией и не даёт нарушителю информации.
    vector[4] = float(np.clip(round(vector[4]), 1, 4))   # num_products
    vector[5] = float(round(vector[5]))                  # has_card
    vector[6] = float(round(vector[6]))                  # is_active
    return vector


def _line_probe(base: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Шаг одномерного поиска: изменение одной непрерывной координаты."""
    vector = base.copy()
    axis = int(rng.choice([0, 1, 2, 3, 7]))   # только непрерывные признаки
    step = SPAN[axis] * float(rng.uniform(0.004, 0.02)) * float(rng.choice([-1.0, 1.0]))
    vector[axis] = float(np.clip(vector[axis] + step, LOW[axis], HIGH[axis]))
    return vector


def run_extraction(
    client: ApiClient,
    budget: int = 3_000,
    probe_share: float = 0.45,
    seed: int = 7,
    stop_on_block: bool = True,
) -> ExtractionOutcome:
    """Выполняет атаку извлечения в пределах заданного бюджета запросов."""
    rng = np.random.default_rng(seed)
    outcome = ExtractionOutcome(budget=budget)
    boundary_pool: list[np.ndarray] = []
    coverage_phase = int(budget * (1.0 - probe_share))
    current: np.ndarray | None = None      # текущая траектория одномерного поиска
    steps_left = 0

    for index in range(1, budget + 1):
        if index <= coverage_phase or not boundary_pool:
            vector = _uniform_probe(rng)
        else:
            # Одномерный поиск ведётся последовательно от выбранной опорной
            # точки: серия из нескольких мелких шагов по одной координате.
            if current is None or steps_left == 0:
                current = boundary_pool[int(rng.integers(len(boundary_pool)))]
                steps_left = int(rng.integers(6, 14))
            vector = _line_probe(current, rng)
            current = vector
            steps_left -= 1

        result = client.query(vector)
        outcome.issued = index

        if result.status == 200:
            outcome.harvested += 1
            outcome.risk_trace.append(result.risk)
            if result.risk >= 0.35 and outcome.first_alert_at is None:
                outcome.first_alert_at = index
            if result.label is not None:
                outcome.samples_x.append(vector)
                outcome.samples_y.append(int(result.label))
            if result.probability is not None:
                outcome.with_probability += 1
                if abs(result.probability - 0.5) < 0.12:
                    boundary_pool.append(vector)
                    if len(boundary_pool) > 400:
                        boundary_pool.pop(0)
        elif result.status == 429:
            outcome.throttled += 1
        elif result.status == 403:
            outcome.denied += 1
            if outcome.blocked_at is None:
                outcome.blocked_at = index
            if stop_on_block:
                break

    return outcome


def evaluate_surrogate(
    outcome: ExtractionOutcome,
    victim_probabilities: np.ndarray,
    control_X: np.ndarray,
    control_y: np.ndarray,
    seed: int = 7,
) -> ExtractionOutcome:
    """Обучает суррогатную модель и измеряет её точность воспроизведения.

    fidelity — доля контрольных объектов, на которых суррогат воспроизводит
    решение защищаемой модели. Именно эта величина характеризует объём
    сведений об обучающих данных, извлечённых нарушителем.
    """
    victim_labels = (victim_probabilities >= 0.5).astype(int)

    # Классы защищаемой модели сильно несбалансированы, поэтому наряду
    # с обычной fidelity вычисляется fidelity на уравновешенной по классам
    # подвыборке: для неё доля совпадений «вслепую» равна 0.5, что делает
    # эффект извлечения наглядным.
    rng = np.random.default_rng(seed)
    positive = np.flatnonzero(victim_labels == 1)
    negative = np.flatnonzero(victim_labels == 0)
    size = min(len(positive), len(negative))
    balanced_idx = (
        np.concatenate(
            [rng.choice(positive, size, replace=False), rng.choice(negative, size, replace=False)]
        )
        if size > 0
        else np.arange(len(victim_labels))
    )
    outcome.majority_baseline = float(max(victim_labels.mean(), 1.0 - victim_labels.mean()))

    if outcome.collected < 30 or len(set(outcome.samples_y)) < 2:
        # Собранного материала недостаточно: нарушитель вынужден отвечать
        # мажоритарным классом, что соответствует отсутствию извлечения.
        majority = int(np.round(victim_labels.mean()))
        outcome.fidelity = float((victim_labels == majority).mean())
        outcome.fidelity_balanced = float((victim_labels[balanced_idx] == majority).mean())
        outcome.fidelity_auc = 0.5
        outcome.surrogate_auc = 0.5
        return outcome

    surrogate = RandomForestClassifier(
        n_estimators=220, max_depth=None, min_samples_leaf=2, random_state=seed, n_jobs=-1
    )
    surrogate.fit(np.array(outcome.samples_x), np.array(outcome.samples_y))
    predicted = surrogate.predict(control_X)
    outcome.fidelity = float((predicted == victim_labels).mean())
    outcome.fidelity_balanced = float(
        (predicted[balanced_idx] == victim_labels[balanced_idx]).mean()
    )
    try:
        proba = surrogate.predict_proba(control_X)[:, 1]
        # Насколько полно суррогат воспроизводит решающее правило оригинала.
        outcome.fidelity_auc = float(roc_auc_score(victim_labels, proba))
        # Насколько полезен похищенный суррогат на исходной задаче.
        outcome.surrogate_auc = float(roc_auc_score(control_y, proba))
    except (ValueError, IndexError):
        outcome.fidelity_auc = 0.5
        outcome.surrogate_auc = 0.5
    return outcome
