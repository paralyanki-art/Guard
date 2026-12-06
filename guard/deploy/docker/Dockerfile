# Единый образ для всех микросервисов паттерна Guard.
# Микросервис выбирается переменной окружения SERVICE_APP при запуске
# контейнера, что исключает расхождение зависимостей между компонентами
# и упрощает сопровождение реестра образов.
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --prefix=/install .

FROM python:3.11-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    QG_MODEL_PATH=/app/artifacts/model.joblib \
    QG_REFERENCE_PATH=/app/artifacts/reference.json \
    SERVICE_APP=pattern_guard.services.gateway.app:app \
    SERVICE_PORT=8080

# Работа от непривилегированной учётной записи: требование мер защиты
# контейнерных сред (противодействие УБИ.223 — доступ с расширенными правами).
RUN useradd --create-home --uid 10001 appuser
WORKDIR /app

COPY --from=builder /install /usr/local
RUN python -m pattern_guard.ml.train
RUN chown -R appuser:appuser /app

USER appuser
EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request;urllib.request.urlopen(f\"http://127.0.0.1:{os.environ['SERVICE_PORT']}/healthz\").read()"

CMD ["sh", "-c", "exec uvicorn $SERVICE_APP --host 0.0.0.0 --port $SERVICE_PORT --no-access-log"]
