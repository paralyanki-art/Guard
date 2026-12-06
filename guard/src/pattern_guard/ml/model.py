"""Обучение и загрузка модели защищаемого приложения."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pattern_guard.ml.dataset import FEATURE_NAMES, Dataset, build_dataset, normalize


@dataclass
class TrainedModel:
    pipeline: Pipeline
    accuracy: float
    roc_auc: float
    n_train: int
    train_accuracy: float = 0.0

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(X)[:, 1]


def train(dataset: Dataset | None = None, seed: int = 42) -> tuple[TrainedModel, Dataset, Dataset]:
    """Обучает модель оттока клиентов и возвращает её вместе с выборками."""
    data = dataset or build_dataset(seed=seed)
    train_ds, test_ds = data.split(test_size=0.3, seed=seed)
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                # Конфигурация с выраженным запоминанием обучающей выборки
                # (точность на обучении близка к единице при точности на
                # контроле около 0.89). Такая настройка типична для прикладных
                # моделей, обучаемых без регуляризации, и именно она делает
                # угрозу УБИ.219 практически реализуемой: отклик модели несёт
                # информацию о составе обучающего набора.
                GradientBoostingClassifier(
                    n_estimators=500,
                    max_depth=8,
                    learning_rate=0.15,
                    random_state=seed,
                ),
            ),
        ]
    )
    pipeline.fit(train_ds.X, train_ds.y)
    proba = pipeline.predict_proba(test_ds.X)[:, 1]
    train_proba = pipeline.predict_proba(train_ds.X)[:, 1]
    model = TrainedModel(
        pipeline=pipeline,
        accuracy=float(accuracy_score(test_ds.y, (proba >= 0.5).astype(int))),
        roc_auc=float(roc_auc_score(test_ds.y, proba)),
        n_train=int(len(train_ds.y)),
        train_accuracy=float(accuracy_score(train_ds.y, (train_proba >= 0.5).astype(int))),
    )
    return model, train_ds, test_ds


def build_reference_profile(train_ds: Dataset) -> dict[str, list[float]]:
    """Эталонный профиль легитимного распределения запросов.

    Для каждого признака сохраняются 1-й и 99-й процентили обучающей выборки
    в нормированных координатах. Сервис безопасности использует профиль для
    вычисления доли запросов, выходящих за пределы рабочей области (признак OOD).
    """
    normed = np.array([normalize(row) for row in train_ds.X])
    return {
        "lo": np.percentile(normed, 1, axis=0).tolist(),
        "hi": np.percentile(normed, 99, axis=0).tolist(),
        "names": list(FEATURE_NAMES),
    }


def save(model: TrainedModel, profile: dict, model_path: str, reference_path: str) -> None:
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": model.pipeline,
            "accuracy": model.accuracy,
            "roc_auc": model.roc_auc,
            "n_train": model.n_train,
            "train_accuracy": model.train_accuracy,
        },
        model_path,
    )
    Path(reference_path).parent.mkdir(parents=True, exist_ok=True)
    Path(reference_path).write_text(json.dumps(profile, ensure_ascii=False, indent=2), "utf-8")


def load(model_path: str) -> TrainedModel:
    """Загружает модель; при отсутствии артефакта обучает и сохраняет её."""
    if not os.path.exists(model_path):
        model, train_ds, _ = train()
        save(model, build_reference_profile(train_ds), model_path, _default_reference(model_path))
        return model
    blob = joblib.load(model_path)
    return TrainedModel(
        pipeline=blob["pipeline"],
        accuracy=blob["accuracy"],
        roc_auc=blob["roc_auc"],
        n_train=blob["n_train"],
        train_accuracy=blob.get("train_accuracy", 0.0),
    )


def load_reference(reference_path: str) -> dict[str, list[float]]:
    if not os.path.exists(reference_path):
        _, train_ds, _ = train()
        profile = build_reference_profile(train_ds)
        Path(reference_path).parent.mkdir(parents=True, exist_ok=True)
        Path(reference_path).write_text(json.dumps(profile, ensure_ascii=False, indent=2), "utf-8")
        return profile
    return json.loads(Path(reference_path).read_text("utf-8"))


def _default_reference(model_path: str) -> str:
    return str(Path(model_path).with_name("reference.json"))
