import json
import random
import sys
import time
import urllib.error
import urllib.request

BASE, TOKEN = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 100
DELAY = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0

def clip(x, lo, hi):
    return max(lo, min(hi, x))


def random_query():
    """Обычный клиент: значения сосредоточены вокруг типичных, без перебора области."""
    return {
        "credit_score": clip(random.gauss(650, 60), 450, 800),
        "age": clip(random.gauss(40, 9), 22, 65),
        "tenure": clip(random.gauss(5, 2), 1, 9),
        "balance": clip(abs(random.gauss(60_000, 40_000)), 0, 180_000),
        "salary": clip(random.gauss(90_000, 30_000), 30_000, 200_000),
        "num_products": random.choice([1, 1, 2, 2, 2, 3]),
        "has_card": random.choice([0, 1, 1]),
        "is_active": random.choice([0, 1, 1]),
    }


OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # без системного прокси


def send(features):
    req = urllib.request.Request(
        BASE + "/api/v1/predict",
        data=json.dumps({"features": features}).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + TOKEN},
    )
    try:
        with OPENER.open(req, timeout=10) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, {"detail": e.read().decode("utf-8", "replace")[:80]}
    except OSError:
        return 0, {"detail": "нет ответа (тайм-аут)"}


print("№    HTTP  решение      огрубление   риск   вероятность")
for i in range(1, N + 1):
    status, body = send(random_query())
    if i % 10 == 0 or status in (0, 403, 429):
        print(
            f"{i:<4} {status:<5} {str(body.get('decision', '-')):<12} "
            f"{str(body.get('guard', '-')):<12} {body.get('risk', '-')!s:<6} "
            f"{body.get('probability', '-')}"
        )
    if status == 403:
        print("Субъект заблокирован.")
        break
    time.sleep(DELAY)
