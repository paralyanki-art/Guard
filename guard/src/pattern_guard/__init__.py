"""Guard: паттерн защиты обучающих данных (УБИ.219)."""

import os

__version__ = "1.0.0"

# Обращения между микросервисами идут по адресу обратной петли и не должны
# проходить через системный прокси-сервер (VPN, корпоративный прокси): иначе
# запросы к 127.0.0.1 зависают. Задание NO_PROXY отключает прокси для локальных
# адресов, в том числе взятый из настроек Windows.
_LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")
_merged = [h for h in os.environ.get("NO_PROXY", os.environ.get("no_proxy", "")).split(",") if h]
for _host in _LOCAL_HOSTS:
    if _host not in _merged:
        _merged.append(_host)
os.environ["NO_PROXY"] = os.environ["no_proxy"] = ",".join(_merged)
