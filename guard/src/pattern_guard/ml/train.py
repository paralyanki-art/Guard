"""Точка входа обучения модели защищаемого приложения (``qg-train``)."""

from __future__ import annotations

from pattern_guard.common.config import get_settings
from pattern_guard.ml.model import build_reference_profile, save, train


def main() -> None:
    settings = get_settings()
    model, train_ds, _ = train(seed=settings.random_seed)
    profile = build_reference_profile(train_ds)
    save(model, profile, settings.model_path, settings.reference_path)
    print(
        f"модель обучена: accuracy={model.accuracy:.4f} "
        f"train_accuracy={model.train_accuracy:.4f} "
        f"roc_auc={model.roc_auc:.4f} объём обучающей выборки={model.n_train}"
    )
    print(f"артефакты: {settings.model_path}, {settings.reference_path}")


if __name__ == "__main__":
    main()
