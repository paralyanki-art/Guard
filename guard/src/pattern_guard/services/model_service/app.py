"""Микросервис защищаемого приложения (model-service).

Содержит модель машинного обучения, обученную на наборе данных, который
является объектом воздействия угрозы УБИ.219. Сервис доступен только из
внутренней сети кластера: политика NetworkPolicy разрешает входящие
соединения исключительно от шлюза, поэтому обратиться к модели в обход
сервиса безопасности невозможно.
"""

from __future__ import annotations

import numpy as np
from fastapi import FastAPI

from pattern_guard.common.config import Settings, get_settings
from pattern_guard.common.logging import configure_logging
from pattern_guard.common.metrics import metrics_router
from pattern_guard.common.schemas import InternalPredictRequest, InternalPredictResponse
from pattern_guard.ml.dataset import FEATURE_NAMES, to_vector
from pattern_guard.ml.model import load
from pattern_guard.services.model_service.guard import apply_guard

SERVICE = "model-service"


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    configure_logging(SERVICE)
    app = FastAPI(title="Guard · model-service", version="1.0.0")

    model = load(cfg.model_path)
    rng = np.random.default_rng(cfg.random_seed)

    app.state.settings = cfg
    app.state.model = model

    @app.post("/internal/predict", response_model=InternalPredictResponse)
    def predict(request: InternalPredictRequest) -> InternalPredictResponse:
        vector = to_vector(request.features).reshape(1, -1)
        raw = float(model.predict_proba(vector)[0])
        label, probability = apply_guard(
            raw,
            request.guard,
            request.quantization_step or cfg.quantization_step,
            request.noise_scale or cfg.noise_scale,
            rng,
        )
        return InternalPredictResponse(label=label, probability=probability, raw_probability=raw)

    @app.get("/internal/model-info")
    def model_info() -> dict:
        """Публикует только метаданные качества, но не параметры модели."""
        return {
            "features": list(FEATURE_NAMES),
            "accuracy": round(model.accuracy, 4),
            "roc_auc": round(model.roc_auc, 4),
            "train_size": model.n_train,
        }

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "service": SERVICE}

    app.include_router(metrics_router())
    return app


app = create_app()
