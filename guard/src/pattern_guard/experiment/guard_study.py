"""Исследование компромисса «стойкость — полезность» для огрубления ответа.

Огрубление отклика (квантование с аддитивным шумом Лапласа и сведение ответа
к метке класса) снижает объём сведений об обучающей выборке, извлекаемых
из одного обращения, но одновременно ухудшает полезность ответа для
добросовестного пользователя. Модуль количественно оценивает оба эффекта:

* стойкость — площадь под ROC-кривой атаки определения принадлежности
  записи обучающей выборке, вычисленная непосредственно по откликам модели;
* полезность — доля обращений, у которых огрубление изменило метку класса,
  и средняя абсолютная погрешность возвращаемой вероятности.

Расчёт выполняется без обращения к микросервисам, что делает его быстрым
и полностью воспроизводимым.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from pattern_guard.ml.model import load, train

# Исследуемые сочетания (шаг квантования, масштаб шума).
GRID: tuple[tuple[float, float], ...] = (
    (0.00, 0.00),
    (0.05, 0.00),
    (0.05, 0.03),
    (0.10, 0.05),
    (0.20, 0.10),
    (0.25, 0.15),
)
REPEATS = 9
SAMPLE = 400


def _apply(probabilities: np.ndarray, step: float, noise: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = probabilities + rng.laplace(0.0, noise, len(probabilities)) if noise > 0 else probabilities.copy()
    if step > 0:
        values = np.round(values / step) * step
    return np.clip(values, 0.0, 1.0)


def _mia_auc(probabilities: np.ndarray, labels: np.ndarray, membership: np.ndarray) -> float:
    confidence = np.where(labels == 1, probabilities, 1.0 - probabilities)
    return float(roc_auc_score(membership, confidence))


def run_guard_study(model_path: str = "artifacts/model.joblib", seed: int = 42) -> dict:
    model = load(model_path)
    _, train_ds, test_ds = train(seed=seed)
    rng = np.random.default_rng(seed)

    members = rng.choice(len(train_ds.y), SAMPLE, replace=False)
    outsiders = rng.choice(len(test_ds.y), SAMPLE, replace=False)
    X = np.vstack([train_ds.X[members], test_ds.X[outsiders]])
    y = np.concatenate([train_ds.y[members], test_ds.y[outsiders]])
    membership = np.concatenate([np.ones(SAMPLE), np.zeros(SAMPLE)])

    raw = model.predict_proba(X)
    raw_labels = (raw >= 0.5).astype(int)

    rows: list[dict] = []
    for step, noise in GRID:
        aucs, flips, errors = [], [], []
        for repeat in range(REPEATS):
            guarded = _apply(raw, step, noise, seed + repeat)
            aucs.append(_mia_auc(guarded, y, membership))
            flips.append(float(((guarded >= 0.5).astype(int) != raw_labels).mean()))
            errors.append(float(np.abs(guarded - raw).mean()))
        rows.append(
            {
                "quantization_step": step,
                "noise_scale": noise,
                "mia_auc": round(float(np.mean(aucs)), 4),
                "mia_auc_std": round(float(np.std(aucs)), 4),
                "label_flip_rate": round(float(np.mean(flips)), 5),
                "mean_abs_error": round(float(np.mean(errors)), 4),
            }
        )

    # Предельный случай: возвращается только метка класса (один бит).
    label_only = raw_labels.astype(float)
    rows.append(
        {
            "quantization_step": None,
            "noise_scale": None,
            "mode": "label_only",
            "mia_auc": round(_mia_auc(label_only, y, membership), 4),
            "mia_auc_std": 0.0,
            "label_flip_rate": 0.0,
            "mean_abs_error": round(float(np.abs(label_only - raw).mean()), 4),
        }
    )
    return {"sample_per_class": SAMPLE, "repeats": REPEATS, "rows": rows}
