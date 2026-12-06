"""Зависимость результативности извлечения от числа полученных откликов.

Механизм защиты не делает атаку извлечения невозможной — он ограничивает
число откликов, которые нарушитель успевает получить до блокировки. Поэтому
решающей характеристикой является не факт наличия защиты, а положение точки
отсечения на кривой «объём полученных откликов — качество суррогата».

Модуль строит эту кривую: для ряда значений бюджета формируются зондирующие
запросы, по откликам защищаемой модели обучается суррогат и измеряются

* fidelity_auc — площадь под ROC-кривой суррогата относительно решений
  защищаемой модели (полнота воспроизведения решающего правила);
* fidelity_balanced — доля совпадений решений на уравновешенной по классам
  контрольной выборке (для неё случайное угадывание даёт 0.5);
* surrogate_auc — полезность похищенного суррогата на исходной задаче.

Расчёт ведётся напрямую по модели, без обращения к микросервисам, поэтому
соответствует нарушителю, не ограниченному никакими мерами защиты.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from pattern_guard.attack.extraction import _line_probe, _uniform_probe
from pattern_guard.ml.model import TrainedModel, load, train

BUDGETS: tuple[int, ...] = (60, 120, 240, 480, 960, 2_400, 4_800, 9_600)
PROBE_SHARE = 0.45


def _build_probes(model: TrainedModel, budget: int, seed: int) -> np.ndarray:
    """Формирует запросы нарушителя: покрытие области и одномерный поиск."""
    rng = np.random.default_rng(seed)
    coverage = max(1, int(budget * (1.0 - PROBE_SHARE)))
    queries = [_uniform_probe(rng) for _ in range(coverage)]

    probabilities = model.predict_proba(np.array(queries))
    pool = [queries[i] for i in np.flatnonzero(np.abs(probabilities - 0.5) < 0.12)]
    if not pool:
        pool = queries[: max(1, len(queries) // 10)]

    current, steps_left = None, 0
    for _ in range(budget - coverage):
        if current is None or steps_left == 0:
            current = pool[int(rng.integers(len(pool)))]
            steps_left = int(rng.integers(6, 14))
        current = _line_probe(current, rng)
        queries.append(current)
        steps_left -= 1
    return np.array(queries)


def run_budget_study(
    model_path: str = "artifacts/model.joblib",
    seed: int = 42,
    control_size: int = 1_500,
) -> dict:
    model = load(model_path)
    _, _, test_ds = train(seed=seed)
    rng = np.random.default_rng(seed)

    control_idx = rng.choice(len(test_ds.y), min(control_size, len(test_ds.y)), replace=False)
    control_X, control_y = test_ds.X[control_idx], test_ds.y[control_idx]
    victim_labels = (model.predict_proba(control_X) >= 0.5).astype(int)

    positive = np.flatnonzero(victim_labels == 1)
    negative = np.flatnonzero(victim_labels == 0)
    size = min(len(positive), len(negative))
    balanced = np.concatenate(
        [rng.choice(positive, size, replace=False), rng.choice(negative, size, replace=False)]
    )

    rows: list[dict] = []
    for budget in BUDGETS:
        queries = _build_probes(model, budget, seed=7)
        answers = (model.predict_proba(queries) >= 0.5).astype(int)
        if len(set(answers)) < 2:
            continue
        surrogate = RandomForestClassifier(
            n_estimators=220, min_samples_leaf=2, random_state=7, n_jobs=-1
        ).fit(queries, answers)
        proba = surrogate.predict_proba(control_X)[:, 1]
        predicted = surrogate.predict(control_X)
        rows.append(
            {
                "responses": budget,
                "fidelity": round(float((predicted == victim_labels).mean()), 4),
                "fidelity_balanced": round(
                    float((predicted[balanced] == victim_labels[balanced]).mean()), 4
                ),
                "fidelity_auc": round(float(roc_auc_score(victim_labels, proba)), 4),
                "surrogate_auc": round(float(roc_auc_score(control_y, proba)), 4),
            }
        )
    return {
        "victim_auc": round(model.roc_auc, 4),
        "control_size": int(len(control_y)),
        "balanced_size": int(len(balanced)),
        "rows": rows,
    }
