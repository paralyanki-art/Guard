import json
import random
import sys
import time
import urllib.error
import urllib.request

BASE, TOKEN = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 300
DELAY = float(sys.argv[4]) if len(sys.argv) > 4 else 0.3

RANGES = {
    "credit_score": (300, 850),
    "age": (18, 80),
    "tenure": (0, 10),
    "balance": (0, 250_000),
    "salary": (10_000, 300_000),
}


def random_query():
    q = {k: random.uniform(lo, hi) for k, (lo, hi) in RANGES.items()}
    q["num_products"] = random.randint(1, 4)
    q["has_card"] = random.randint(0, 1)
    q["is_active"] = random.randint(0, 1)
    return q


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
        print("Субъект заблокирован. Атака остановлена.")
        break
    time.sleep(DELAY)
