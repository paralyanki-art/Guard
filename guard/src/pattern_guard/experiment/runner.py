"""Стенд натурного эксперимента для проверки гипотезы исследования.

Гипотеза: размещение шаблонного механизма защиты (паттерна Guard)
между нарушителем и защищаемым приложением позволяет снизить результативность
атаки извлечения обучающих данных при приемлемом побочном воздействии
на легитимных пользователей.

Эксперимент состоит из пяти сценариев.

С1. Базовая линия. Механизм защиты переведён в режим наблюдения: риск
    вычисляется и журналируется, но решения не применяются. Нарушитель
    выполняет атаку извлечения в полном объёме бюджета запросов.
С2. Защита включена. Тот же сценарий атаки при работающем механизме.
С3. Скрытная атака определения принадлежности. Нарушитель обращается
    с запросами из клиентского распределения, не повышая поведенческий риск.
С4. То же при включённом базовом уровне огрубления ответа.
С5. Легитимный трафик при включённой защите: доля ложных срабатываний
    и накладные расходы по времени отклика.
"""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from pattern_guard.attack.client import ApiClient
from pattern_guard.attack.extraction import evaluate_surrogate, run_extraction
from pattern_guard.attack.legitimate import run_legitimate_traffic
from pattern_guard.attack.membership import run_membership_inference
from pattern_guard.common.config import Settings, get_settings
from pattern_guard.common.http import build_client
from pattern_guard.experiment.budget_study import run_budget_study
from pattern_guard.experiment.guard_study import run_guard_study
from pattern_guard.common.schemas import GuardMode, Tier
from pattern_guard.ml.dataset import to_dict
from pattern_guard.ml.model import load, train
from pattern_guard.scripts.run_stack import ServiceStack

CONTROL_SIZE = 1_500
MIA_SIZE = 400


def _post(settings: Settings, path: str, **params: Any) -> None:
    httpx.post(f"{settings.url('security')}{path}", params=params, timeout=10.0).raise_for_status()


def _reset(settings: Settings) -> None:
    httpx.post(f"{settings.url('security')}/security/reset", timeout=10.0)
    httpx.post(f"{settings.url('audit')}/audit/reset", timeout=10.0)


def _direct_model_latency(settings: Settings, vectors: np.ndarray) -> list[float]:
    """Время отклика модели в обход механизма защиты — база для накладных расходов."""
    latencies: list[float] = []
    with build_client(settings) as http:
        for vector in vectors:
            response = http.post(
                f"{settings.url('model')}/internal/predict",
                json={"features": to_dict(vector), "guard": "none"},
            )
            response.raise_for_status()
            latencies.append(response.elapsed.total_seconds())
    return latencies


def run_experiment(
    budget: int = 2_400,
    legit_clients: int = 5,
    legit_requests: int = 120,
    settings: Settings | None = None,
    verbose: bool = True,
) -> dict:
    cfg = settings or get_settings()
    say = print if verbose else (lambda *a, **k: None)

    # --- подготовка данных для оценки результативности атаки ----------------
    model = load(cfg.model_path)
    _, train_ds, test_ds = train(seed=cfg.random_seed)
    rng = np.random.default_rng(cfg.random_seed)

    control_idx = rng.choice(len(test_ds.y), min(CONTROL_SIZE, len(test_ds.y)), replace=False)
    control_X, control_y = test_ds.X[control_idx], test_ds.y[control_idx]
    victim_proba = model.predict_proba(control_X)

    member_idx = rng.choice(len(train_ds.y), MIA_SIZE, replace=False)
    outsider_idx = rng.choice(len(test_ds.y), MIA_SIZE, replace=False)
    members_X, members_y = train_ds.X[member_idx], train_ds.y[member_idx]
    outsiders_X, outsiders_y = test_ds.X[outsider_idx], test_ds.y[outsider_idx]

    results: dict[str, Any] = {
        "meta": {
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "budget": budget,
            "control_size": int(len(control_y)),
            "mia_size": MIA_SIZE,
            "model": {
                "accuracy": round(model.accuracy, 4),
                "train_accuracy": round(model.train_accuracy, 4),
                "roc_auc": round(model.roc_auc, 4),
                "train_size": model.n_train,
            },
            "thresholds": {
                "degrade": cfg.risk_degrade_threshold,
                "label_only": cfg.risk_label_only_threshold,
                "throttle": cfg.risk_throttle_threshold,
                "block": cfg.risk_block_threshold,
            },
        }
    }

    with ServiceStack(cfg) as stack:  # noqa: F841 — контекст удерживает сервисы
        say("стенд поднят, микросервисы готовы\n")

        # --- эталонное время отклика модели без механизма защиты ------------
        base_latency = _direct_model_latency(cfg, control_X[:200])
        results["baseline_latency"] = {
            "p50_ms": round(statistics.median(base_latency) * 1000, 3),
            "p95_ms": round(float(np.percentile(base_latency, 95)) * 1000, 3),
        }

        # ================= С1. Базовая линия (режим наблюдения) =============
        say("С1: атака извлечения без применения защиты (режим наблюдения)")
        _reset(cfg)
        _post(cfg, "/security/mode", enforce=False)
        _post(cfg, "/security/baseline-guard", mode=GuardMode.NONE.value)

        attacker = ApiClient(cfg, subject_id="adversary-baseline", tier=Tier.PARTNER)
        s1 = run_extraction(attacker, budget=budget, seed=7, stop_on_block=False)
        s1 = evaluate_surrogate(s1, victim_proba, control_X, control_y, seed=7)
        attacker.close()
        results["s1_extraction_baseline"] = _extraction_summary(s1)
        say(f"   выполнено запросов: {s1.issued}, получено откликов: {s1.harvested}")
        say(f"   fidelity: {s1.fidelity:.4f} (сбалансир. {s1.fidelity_balanced:.4f}), "
            f"AUC воспроизведения: {s1.fidelity_auc:.4f}")
        say(f"   расчётный риск достиг: {max(s1.risk_trace or [0]):.4f}\n")

        # ================= С2. Защита включена ==============================
        say("С2: та же атака при включённом механизме защиты")
        _reset(cfg)
        _post(cfg, "/security/mode", enforce=True)

        attacker = ApiClient(cfg, subject_id="adversary-guarded", tier=Tier.PARTNER)
        s2 = run_extraction(attacker, budget=budget, seed=7, stop_on_block=True)
        s2 = evaluate_surrogate(s2, victim_proba, control_X, control_y, seed=7)
        subject_state = httpx.get(
            f"{cfg.url('security')}/security/subjects/adversary-guarded", timeout=10.0
        ).json()
        attacker.close()
        results["s2_extraction_guarded"] = _extraction_summary(s2) | {
            "subject_state": subject_state
        }
        results["audit_after_attack"] = httpx.get(
            f"{cfg.url('audit')}/audit/incidents", timeout=10.0
        ).json()
        say(f"   атака прервана на запросе: {s2.blocked_at}")
        say(f"   первое срабатывание на запросе: {s2.first_alert_at}")
        say(f"   получено откликов: {s2.harvested}, из них с вероятностью: {s2.with_probability}")
        say(
            f"   fidelity: {s2.fidelity:.4f} (сбалансир. {s2.fidelity_balanced:.4f}), "
            f"AUC воспроизведения: {s2.fidelity_auc:.4f}\n"
        )

        # ============ С3. Скрытная атака определения принадлежности ==========
        say("С3: скрытная атака определения принадлежности (без базового огрубления)")
        _reset(cfg)
        _post(cfg, "/security/baseline-guard", mode=GuardMode.NONE.value)
        mia_client = ApiClient(cfg, subject_id="adversary-mia-plain", tier=Tier.PARTNER)
        s3 = run_membership_inference(
            mia_client, members_X, members_y, outsiders_X, outsiders_y
        )
        mia_state = httpx.get(
            f"{cfg.url('security')}/security/subjects/adversary-mia-plain", timeout=10.0
        ).json()
        mia_client.close()
        results["s3_membership_plain"] = asdict(s3) | {"subject_state": mia_state}
        say(f"   AUC атаки: {s3.auc:.4f}, преимущество нарушителя: {s3.advantage:.4f}")
        say(f"   проверено записей: {s3.answered} из {s3.queried}, отказов: {s3.denied}")
        say(f"   поведенческий риск субъекта: {mia_state.get('risk')}\n")

        # ============ С4. То же при базовом огрублении ответа ================
        say("С4: та же атака при включённом базовом огрублении ответа")
        _reset(cfg)
        _post(cfg, "/security/baseline-guard", mode=GuardMode.QUANTIZE.value)
        mia_client = ApiClient(cfg, subject_id="adversary-mia-guarded", tier=Tier.PARTNER)
        s4 = run_membership_inference(
            mia_client, members_X, members_y, outsiders_X, outsiders_y
        )
        mia_client.close()
        results["s4_membership_guarded"] = asdict(s4)
        say(f"   AUC атаки: {s4.auc:.4f}, преимущество нарушителя: {s4.advantage:.4f}\n")

        # ====== С4б. Влияние квоты класса пользователя на охват утечки ========
        say("С4б: та же атака от внешнего пользователя базового класса (квота 300)")
        _reset(cfg)
        _post(cfg, "/security/baseline-guard", mode=GuardMode.QUANTIZE.value)
        mia_client = ApiClient(cfg, subject_id="adversary-mia-basic", tier=Tier.BASIC)
        s4b = run_membership_inference(
            mia_client, members_X, members_y, outsiders_X, outsiders_y
        )
        mia_client.close()
        results["s4b_membership_quota"] = asdict(s4b)
        say(f"   проверено записей: {s4b.answered} из {s4b.queried}, отказов: {s4b.denied}")
        say(f"   AUC атаки: {s4b.auc:.4f}\n")

        # ================= С5. Легитимный трафик =============================
        say("С5: легитимный трафик при включённой защите")
        _reset(cfg)
        _post(cfg, "/security/baseline-guard", mode=GuardMode.NONE.value)
        legit = run_legitimate_traffic(
            cfg, n_clients=legit_clients, requests_per_client=legit_requests, seed=21
        )
        results["s5_legitimate"] = {
            "requests": legit.requests,
            "served": legit.served,
            "degraded": legit.degraded,
            "throttled": legit.throttled,
            "denied": legit.denied,
            "false_positive_rate": round(legit.false_positive_rate, 5),
            "mean_risk": round(legit.mean_risk, 4),
            "max_risk": round(legit.max_risk, 4),
            "latency_p50_ms": round(legit.latency_p50 * 1000, 3),
            "latency_p95_ms": round(legit.latency_p95 * 1000, 3),
        }
        say(f"   обращений: {legit.requests}, обслужено: {legit.served}")
        say(f"   доля ложных срабатываний: {legit.false_positive_rate:.4%}")
        say(f"   средний риск: {legit.mean_risk:.4f}, максимальный: {legit.max_risk:.4f}")
        say(f"   время отклика p50/p95: {legit.latency_p50*1000:.2f}/{legit.latency_p95*1000:.2f} мс\n")

        results["s5_legitimate"]["overhead_p50_ms"] = round(
            results["s5_legitimate"]["latency_p50_ms"] - results["baseline_latency"]["p50_ms"], 3
        )
        results["s5_legitimate"]["overhead_p95_ms"] = round(
            results["s5_legitimate"]["latency_p95_ms"] - results["baseline_latency"]["p95_ms"], 3
        )

        # --- срез метрик и журнала аудита -----------------------------------
        results["audit"] = httpx.get(f"{cfg.url('audit')}/audit/summary", timeout=10.0).json()
        results["metrics"] = _scrape_metrics(cfg)

    # Дополнительное исследование компромисса «стойкость — полезность».
    results["guard_study"] = run_guard_study(cfg.model_path, cfg.random_seed)
    # Кривая «объём полученных откликов — качество суррогата».
    results["budget_study"] = run_budget_study(cfg.model_path, cfg.random_seed, CONTROL_SIZE)
    results["conclusions"] = _conclusions(results)
    return results


def _extraction_summary(outcome) -> dict:
    return {
        "budget": outcome.budget,
        "issued": outcome.issued,
        "harvested": outcome.harvested,
        "with_probability": outcome.with_probability,
        "collected_samples": outcome.collected,
        "denied": outcome.denied,
        "throttled": outcome.throttled,
        "blocked_at": outcome.blocked_at,
        "first_alert_at": outcome.first_alert_at,
        "max_risk": round(max(outcome.risk_trace), 4) if outcome.risk_trace else 0.0,
        "fidelity": round(outcome.fidelity, 4),
        "fidelity_balanced": round(outcome.fidelity_balanced, 4),
        "fidelity_auc": round(outcome.fidelity_auc, 4),
        "majority_baseline": round(outcome.majority_baseline, 4),
        "surrogate_auc": round(outcome.surrogate_auc, 4),
    }


def _scrape_metrics(cfg: Settings) -> dict:
    """Снимает ключевые показатели с эндпоинтов /metrics микросервисов."""
    wanted = (
        "qg_requests_total",
        "qg_alerts_total",
        "qg_blocked_subjects",
        "qg_tracked_subjects",
        "qg_audit_events_total",
        "qg_decision_latency_seconds_sum",
        "qg_decision_latency_seconds_count",
        "qg_request_latency_seconds_sum",
        "qg_request_latency_seconds_count",
    )
    collected: dict[str, float] = {}
    for service in ("gateway", "security", "audit"):
        try:
            text = httpx.get(f"{cfg.url(service)}/metrics", timeout=5.0).text
        except httpx.HTTPError:
            continue
        for line in text.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            name, _, value = line.rpartition(" ")
            if name.split("{")[0] in wanted:
                try:
                    collected[name] = float(value)
                except ValueError:
                    continue
    return collected


def _conclusions(results: dict) -> dict:
    s1 = results["s1_extraction_baseline"]
    s2 = results["s2_extraction_guarded"]
    s3 = results["s3_membership_plain"]
    s4 = results["s4_membership_guarded"]
    legit = results["s5_legitimate"]

    fidelity_drop = s1["fidelity_balanced"] - s2["fidelity_balanced"]
    return {
        "fidelity_baseline": s1["fidelity"],
        "fidelity_guarded": s2["fidelity"],
        "fidelity_balanced_baseline": s1["fidelity_balanced"],
        "fidelity_balanced_guarded": s2["fidelity_balanced"],
        "fidelity_absolute_drop": round(fidelity_drop, 4),
        "fidelity_relative_drop_pct": round(
            100.0 * fidelity_drop / s1["fidelity_balanced"], 2
        ) if s1["fidelity_balanced"] else 0.0,
        "query_budget_denied_pct": round(
            100.0 * (1.0 - s2["harvested"] / max(1, s2["budget"])), 2
        ),
        "detection_latency_requests": s2["first_alert_at"],
        "block_at_request": s2["blocked_at"],
        "fidelity_auc_baseline": s1["fidelity_auc"],
        "fidelity_auc_guarded": s2["fidelity_auc"],
        "surrogate_auc_baseline": s1["surrogate_auc"],
        "surrogate_auc_guarded": s2["surrogate_auc"],
        "mia_auc_plain": s3["auc"],
        "mia_auc_guarded": s4["auc"],
        "mia_records_probed_partner": s3["answered"],
        "mia_records_probed_basic": results["s4b_membership_quota"]["answered"],
        "mia_records_requested": s3["queried"],
        "mia_scope_reduction_pct": round(
            100.0
            * (1.0 - results["s4b_membership_quota"]["answered"] / max(1, s3["answered"])),
            2,
        ),
        "mia_advantage_drop_pct": round(
            100.0 * (s3["advantage"] - s4["advantage"]) / s3["advantage"], 2
        ) if s3["advantage"] else 0.0,
        "false_positive_rate": legit["false_positive_rate"],
        "overhead_p95_ms": legit["overhead_p95_ms"],
    }


def save_results(results: dict, path: str = "artifacts/experiment.json") -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(results, ensure_ascii=False, indent=2), "utf-8")
    return target
