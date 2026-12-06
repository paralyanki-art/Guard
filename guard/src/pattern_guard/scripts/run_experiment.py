"""Запуск натурного эксперимента (``qg-experiment``)."""

from __future__ import annotations

import argparse
import sys

from pattern_guard.common.config import get_settings
from pattern_guard.experiment.runner import run_experiment, save_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Эксперимент по проверке паттерна Guard")
    parser.add_argument("--budget", type=int, default=2400, help="бюджет запросов нарушителя")
    parser.add_argument("--legit-clients", type=int, default=5)
    parser.add_argument("--legit-requests", type=int, default=120)
    parser.add_argument("--out", default="artifacts/experiment.json")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    results = run_experiment(
        budget=args.budget,
        legit_clients=args.legit_clients,
        legit_requests=args.legit_requests,
        settings=get_settings(),
    )
    path = save_results(results, args.out)
    print(f"результаты сохранены: {path}")


if __name__ == "__main__":
    main()
