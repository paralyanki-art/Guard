#!/usr/bin/env bash
# Регистрирует субъекта доступа и выпускает для него токен JWT,
# обращаясь к auth-service изнутри сети Docker Compose.
#
# auth-service намеренно не публикует порт наружу — это часть архитектуры
# паттерна: любые обращения к внутренним микросервисам должны идти через
# сеть кластера, а не с хоста напрямую. Скрипт выполняет регистрацию и
# выпуск токена через `docker exec` в контейнере api-gateway, у которого
# есть сетевой доступ к auth-service по имени сервиса Docker Compose.
#
# Использование:
#   ./deploy/get-token.sh [subject_id] [tier] [container]
#
#   subject_id — идентификатор субъекта (по умолчанию: demo-<случайное число>)
#   tier       — класс пользователя: basic | partner | internal (по умолчанию: partner)
#   container  — имя контейнера-шлюза (по умолчанию: qg-api-gateway)
#
# Пример:
#   TOKEN=$(./deploy/get-token.sh my-client partner)
#   curl -s -X POST http://localhost:8080/api/v1/predict \
#     -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
#     -d '{"features":{"credit_score":680,"age":44,"tenure":5,"balance":85000,
#          "num_products":2,"has_card":1,"is_active":1,"salary":130000}}'

set -euo pipefail

SUBJECT_ID="${1:-demo-$RANDOM}"
TIER="${2:-partner}"
CONTAINER="${3:-qg-api-gateway}"

if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
  echo "ошибка: контейнер '$CONTAINER' не запущен (docker compose up -d?)" >&2
  exit 1
fi

docker exec "$CONTAINER" python3 -c "
import urllib.request, json, sys

def post(url, payload):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    with urllib.request.urlopen(req) as response:
        return json.loads(response.read())

subject_id, tier = sys.argv[1], sys.argv[2]
registered = post('http://auth-service:8081/auth/register', {'subject_id': subject_id, 'tier': tier})
issued = post('http://auth-service:8081/auth/token', {'api_key': registered['api_key']})
print(issued['access_token'])
" "$SUBJECT_ID" "$TIER"
