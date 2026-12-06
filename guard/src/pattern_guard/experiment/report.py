"""Формирование таблиц отчёта по результатам эксперимента.

Таблицы пояснительной записки порождаются из файла ``artifacts/experiment.json``
автоматически: это исключает расхождение между приведёнными в тексте числами
и фактически полученными результатами.
"""

from __future__ import annotations

import json
from pathlib import Path


def _row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [_row(header), _row(["---"] * len(header))]
    lines.extend(_row(r) for r in rows)
    return "\n".join(lines)


def table_scenarios(data: dict) -> str:
    """Таблица 4.2 — результативность атаки извлечения."""
    s1, s2 = data["s1_extraction_baseline"], data["s2_extraction_guarded"]
    rows = [
        ["Бюджет запросов нарушителя, шт.", str(s1["budget"]), str(s2["budget"])],
        ["Фактически выполнено запросов, шт.", str(s1["issued"]), str(s2["issued"])],
        ["Получено содержательных откликов, шт.", str(s1["harvested"]), str(s2["harvested"])],
        [
            "В том числе со значением вероятности, шт.",
            str(s1["with_probability"]),
            str(s2["with_probability"]),
        ],
        ["Отклонено по ограничению, шт.", str(s1["throttled"]), str(s2["throttled"])],
        ["Отказано после блокировки, шт.", str(s1["denied"]), str(s2["denied"])],
        [
            "Номер запроса первого срабатывания",
            str(s1["first_alert_at"] or "—"),
            str(s2["first_alert_at"] or "—"),
        ],
        [
            "Номер запроса блокировки субъекта",
            str(s1["blocked_at"] or "—"),
            str(s2["blocked_at"] or "—"),
        ],
        ["Максимальная оценка риска", f"{s1['max_risk']:.4f}", f"{s2['max_risk']:.4f}"],
        ["**fidelity (доля совпадений решений)**", f"{s1['fidelity']:.4f}", f"{s2['fidelity']:.4f}"],
        [
            "fidelity на уравновешенной выборке",
            f"{s1['fidelity_balanced']:.4f}",
            f"{s2['fidelity_balanced']:.4f}",
        ],
        [
            "**AUC воспроизведения решающего правила**",
            f"{s1['fidelity_auc']:.4f}",
            f"{s2['fidelity_auc']:.4f}",
        ],
        [
            "AUC суррогата на исходной задаче",
            f"{s1['surrogate_auc']:.4f}",
            f"{s2['surrogate_auc']:.4f}",
        ],
    ]
    return _table(["Показатель", "С1 — защита отключена", "С2 — защита включена"], rows)


def table_membership(data: dict) -> str:
    """Таблица 4.3 — атака определения принадлежности."""
    s3, s4 = data["s3_membership_plain"], data["s4_membership_guarded"]
    s4b = data["s4b_membership_quota"]
    rows = [
        [
            "Класс пользователя",
            "партнёр (240 зап./мин)",
            "партнёр (240 зап./мин)",
            "базовый (60 зап./мин)",
        ],
        ["Базовое огрубление ответа", "нет", "квантование + шум", "квантование + шум"],
        [
            "Запрошено записей, шт.",
            str(s3["queried"]),
            str(s4["queried"]),
            str(s4b["queried"]),
        ],
        [
            "**Проверено записей (охват утечки), шт.**",
            str(s3["answered"]),
            str(s4["answered"]),
            str(s4b["answered"]),
        ],
        ["Отказано, шт.", str(s3["denied"]), str(s4["denied"]), str(s4b["denied"])],
        [
            "**AUC атаки**",
            f"{s3['auc']:.4f}",
            f"{s4['auc']:.4f}",
            f"{s4b['auc']:.4f}",
        ],
        [
            "Преимущество нарушителя",
            f"{s3['advantage']:.4f}",
            f"{s4['advantage']:.4f}",
            f"{s4b['advantage']:.4f}",
        ],
    ]
    return _table(["Показатель", "С3", "С4", "С4б"], rows)


def table_legitimate(data: dict) -> str:
    """Таблица 4.4 — побочное воздействие на легитимный трафик."""
    legit, base = data["s5_legitimate"], data["baseline_latency"]
    rows = [
        ["Обращений выполнено, шт.", str(legit["requests"])],
        ["Обслужено без ограничений, шт.", str(legit["served"])],
        ["Ответ огрублён, шт.", str(legit["degraded"])],
        ["Ограничено по частоте, шт.", str(legit["throttled"])],
        ["Отказано, шт.", str(legit["denied"])],
        ["**Доля ложных срабатываний**", f"{legit['false_positive_rate']:.4%}"],
        ["Средняя оценка риска", f"{legit['mean_risk']:.4f}"],
        ["Максимальная оценка риска", f"{legit['max_risk']:.4f}"],
        ["Время отклика модели без защиты, медиана, мс", f"{base['p50_ms']:.2f}"],
        ["Время отклика через шлюз, медиана, мс", f"{legit['latency_p50_ms']:.2f}"],
        ["**Накладные расходы, медиана, мс**", f"{legit['overhead_p50_ms']:.2f}"],
        ["Время отклика модели без защиты, 95 %, мс", f"{base['p95_ms']:.2f}"],
        ["Время отклика через шлюз, 95 %, мс", f"{legit['latency_p95_ms']:.2f}"],
        ["**Накладные расходы, 95 %, мс**", f"{legit['overhead_p95_ms']:.2f}"],
    ]
    return _table(["Показатель", "Значение"], rows)


def table_guard_study(data: dict) -> str:
    """Таблица 4.5 — компромисс «стойкость — полезность»."""
    rows = []
    for row in data["guard_study"]["rows"]:
        if row.get("mode") == "label_only":
            mode = "только метка класса"
        elif row["quantization_step"] == 0 and row["noise_scale"] == 0:
            mode = "без огрубления"
        else:
            mode = f"шаг {row['quantization_step']:.2f}, шум {row['noise_scale']:.2f}"
        rows.append(
            [
                mode,
                f"{row['mia_auc']:.4f}",
                f"{row['mia_auc_std']:.4f}",
                f"{row['label_flip_rate']:.3%}",
                f"{row['mean_abs_error']:.4f}",
            ]
        )
    return _table(
        [
            "Режим огрубления",
            "AUC атаки",
            "СКО",
            "Доля изменённых меток",
            "Средняя погрешность вероятности",
        ],
        rows,
    )


def table_budget_study(data: dict) -> str:
    """Таблица 4.6 — зависимость успеха извлечения от числа откликов."""
    rows = [
        [
            str(row["responses"]),
            f"{row['fidelity']:.4f}",
            f"{row['fidelity_balanced']:.4f}",
            f"{row['fidelity_auc']:.4f}",
            f"{row['surrogate_auc']:.4f}",
        ]
        for row in data["budget_study"]["rows"]
    ]
    return _table(
        [
            "Получено откликов, шт.",
            "fidelity",
            "fidelity (уравнов.)",
            "AUC воспроизведения",
            "AUC суррогата",
        ],
        rows,
    )


def table_conclusions(data: dict) -> str:
    """Сводная таблица итоговых показателей."""
    c = data["conclusions"]
    rows = [
        [
            "Доля отклонённого бюджета запросов нарушителя",
            f"{c['query_budget_denied_pct']:.2f} %",
        ],
        ["Обнаружение атаки, номер запроса", str(c["detection_latency_requests"] or "—")],
        ["Блокировка субъекта, номер запроса", str(c["block_at_request"] or "—")],
        [
            "AUC воспроизведения: без защиты → с защитой",
            f"{c['fidelity_auc_baseline']:.4f} → {c['fidelity_auc_guarded']:.4f}",
        ],
        [
            "AUC суррогата на исходной задаче: без защиты → с защитой",
            f"{c['surrogate_auc_baseline']:.4f} → {c['surrogate_auc_guarded']:.4f}",
        ],
        [
            "Охват атаки определения принадлежности (партнёр → базовый класс)",
            f"{c['mia_records_probed_partner']} → {c['mia_records_probed_basic']} записей "
            f"(−{c['mia_scope_reduction_pct']:.2f} %)",
        ],
        [
            "AUC атаки определения принадлежности: без огрубления → с огрублением",
            f"{c['mia_auc_plain']:.4f} → {c['mia_auc_guarded']:.4f}",
        ],
        ["Доля ложных срабатываний на легитимном трафике", f"{c['false_positive_rate']:.4%}"],
        ["Накладные расходы по времени отклика, 95 %", f"{c['overhead_p95_ms']:.2f} мс"],
    ]
    return _table(["Итоговый показатель", "Значение"], rows)


def render(path: str = "artifacts/experiment.json") -> str:
    data = json.loads(Path(path).read_text("utf-8"))
    meta = data["meta"]
    model = meta["model"]
    parts = [
        f"Эксперимент выполнен {meta['started']}.",
        "",
        "**Характеристики защищаемой модели**: "
        f"объём обучающей выборки {model['train_size']}, "
        f"точность на обучении {model['train_accuracy']:.4f}, "
        f"точность на контроле {model['accuracy']:.4f}, "
        f"ROC-AUC на контроле {model['roc_auc']:.4f}.",
        "",
        "### Таблица 4.2 — результативность атаки извлечения обучающих данных",
        "",
        table_scenarios(data),
        "",
        "### Таблица 4.3 — атака определения принадлежности записи обучающей выборке",
        "",
        table_membership(data),
        "",
        "### Таблица 4.4 — побочное воздействие на легитимных пользователей",
        "",
        table_legitimate(data),
        "",
        "### Таблица 4.5 — компромисс «стойкость — полезность» при огрублении ответа",
        "",
        table_guard_study(data),
        "",
        "### Таблица 4.6 — зависимость успеха извлечения от числа полученных откликов",
        "",
        table_budget_study(data),
        "",
        "### Таблица 4.7 — сводные показатели",
        "",
        table_conclusions(data),
    ]
    return "\n".join(parts)


def main() -> None:
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    text = render()
    Path("artifacts/report.md").write_text(text, "utf-8")
    print(text)


if __name__ == "__main__":
    main()
