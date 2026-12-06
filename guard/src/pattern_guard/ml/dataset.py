"""Обучающий набор данных защищаемого приложения.

В качестве защищаемого приложения рассматривается сервис прогнозирования
оттока клиентов банка (аналог набора Bank Customer Churn Prediction).
Набор порождается детерминированно по фиксированному зерну генератора
случайных чисел: это делает эксперимент полностью воспроизводимым и
снимает необходимость распространять персональные данные вместе с работой.

Именно этот набор является объектом воздействия угрозы УБИ.219.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FEATURE_NAMES: tuple[str, ...] = (
    "credit_score",
    "age",
    "tenure",
    "balance",
    "num_products",
    "has_card",
    "is_active",
    "salary",
)

# Область допустимых значений каждого признака. Используется для нормировки
# вектора запроса в сервисе безопасности и для генерации зондирующих запросов.
FEATURE_RANGES: dict[str, tuple[float, float]] = {
    "credit_score": (300.0, 850.0),
    "age": (18.0, 80.0),
    "tenure": (0.0, 10.0),
    "balance": (0.0, 250_000.0),
    "num_products": (1.0, 4.0),
    "has_card": (0.0, 1.0),
    "is_active": (0.0, 1.0),
    "salary": (10_000.0, 300_000.0),
}


@dataclass(frozen=True)
class Dataset:
    X: np.ndarray
    y: np.ndarray
    names: tuple[str, ...] = FEATURE_NAMES

    def split(self, test_size: float = 0.3, seed: int = 42) -> tuple["Dataset", "Dataset"]:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(self.y))
        cut = int(len(self.y) * (1.0 - test_size))
        tr, te = idx[:cut], idx[cut:]
        return Dataset(self.X[tr], self.y[tr]), Dataset(self.X[te], self.y[te])


def _sample_population(rng: np.random.Generator, n: int) -> np.ndarray:
    """Порождает реалистичное клиентское население.

    Признаки скоррелированы (возраст влияет на баланс и стаж обслуживания),
    распределения — усечённые нормальные, а не равномерные. Это принципиально:
    легитимный трафик сосредоточен в плотной области, тогда как зондирующие
    запросы нарушителя покрывают область определения равномерно.
    """
    age = np.clip(rng.normal(41, 11, n), 18, 80)
    credit = np.clip(rng.normal(650, 95, n) + (age - 41) * 0.6, 300, 850)
    tenure = np.clip(rng.normal(5 + (age - 41) * 0.05, 2.6, n), 0, 10)
    balance = np.clip(rng.normal(76_000 + (age - 41) * 900, 62_000, n), 0, 250_000)
    products = np.clip(np.round(rng.normal(1.55, 0.62, n)), 1, 4)
    has_card = (rng.random(n) < 0.71).astype(float)
    active = (rng.random(n) < 0.52).astype(float)
    salary = np.clip(rng.normal(100_000 + credit * 40, 48_000, n), 10_000, 300_000)
    return np.column_stack(
        [credit, age, tenure, balance, products, has_card, active, salary]
    )


def _label(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Целевая переменная: факт оттока клиента.

    Зависимость нелинейная (есть произведение признаков и пороговый эффект
    по возрасту), поэтому задача не решается тривиально и суррогатной модели
    нарушителя действительно требуется много обращений к API.
    """
    credit, age, tenure, balance, products, has_card, active, salary = X.T
    z = (
        -1.20
        + 0.052 * (age - 41)
        - 0.0042 * (credit - 650)
        + 1.35 * (products >= 3)
        - 0.95 * active
        - 0.12 * tenure
        + 1.1e-5 * balance
        - 0.28 * has_card
        + 0.9 * ((age > 55) & (active < 0.5))
        - 1.6e-6 * salary
        + 0.55 * (balance > 150_000) * (products >= 3)
    )
    p = 1.0 / (1.0 + np.exp(-z))
    return (rng.random(len(p)) < p).astype(int)


def build_dataset(n: int = 12_000, seed: int = 42) -> Dataset:
    """Строит обучающий набор данных защищаемого приложения."""
    rng = np.random.default_rng(seed)
    X = _sample_population(rng, n)
    y = _label(X, rng)
    return Dataset(X, y)


def sample_legitimate(n: int, seed: int) -> np.ndarray:
    """Порождает запросы легитимных пользователей (из того же распределения)."""
    return _sample_population(np.random.default_rng(seed), n)


def to_dict(vector: np.ndarray) -> dict[str, float]:
    return {name: float(value) for name, value in zip(FEATURE_NAMES, vector, strict=True)}


def to_vector(payload: dict[str, float]) -> np.ndarray:
    """Преобразует словарь признаков в вектор в каноническом порядке."""
    missing = [name for name in FEATURE_NAMES if name not in payload]
    if missing:
        raise ValueError(f"отсутствуют признаки: {', '.join(missing)}")
    return np.array([float(payload[name]) for name in FEATURE_NAMES], dtype=float)


def normalize(vector: np.ndarray) -> np.ndarray:
    """Приводит вектор признаков к кубу [0, 1]^d по области определения."""
    lo = np.array([FEATURE_RANGES[n][0] for n in FEATURE_NAMES])
    hi = np.array([FEATURE_RANGES[n][1] for n in FEATURE_NAMES])
    return np.clip((vector - lo) / (hi - lo), 0.0, 1.0)
