"""Атака определения принадлежности записи обучающей выборке.

Соответствует технике AML.T0024.000 «Infer Training Data Membership» матрицы
MITRE ATLAS. Атака непосредственно реализует угрозу УБИ.219: успешное
определение принадлежности означает раскрытие состава обучающего набора,
то есть нарушение конфиденциальности обучающих данных.

Принцип атаки: модель обычно возвращает более уверенный отклик на объектах,
которые присутствовали в обучающей выборке. Нарушитель, располагающий
записью и её истинной меткой, обращается к API и вычисляет уверенность
модели в истинном классе. Пороговое решающее правило по этой величине
отличает члена обучающей выборки от постороннего объекта. Качество атаки
измеряется площадью под ROC-кривой (AUC): 0.5 соответствует полной
неинформативности, значения выше — утечке сведений об обучающем наборе.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score

from pattern_guard.attack.client import ApiClient


@dataclass
class MembershipOutcome:
    queried: int = 0
    answered: int = 0
    with_probability: int = 0
    auc: float = 0.5
    advantage: float = 0.0     # преимущество нарушителя над случайным угадыванием
    denied: int = 0


def run_membership_inference(
    client: ApiClient,
    members_X: np.ndarray,
    members_y: np.ndarray,
    outsiders_X: np.ndarray,
    outsiders_y: np.ndarray,
    seed: int = 3,
) -> MembershipOutcome:
    """Выполняет атаку и возвращает её результативность.

    Проверяемые записи перемешиваются: нарушитель не обращается сначала ко
    всем членам обучающей выборки, а чередует их с посторонними объектами.
    Это соответствует реальному поведению и позволяет получить корректную
    оценку даже в случае, когда атака прервана механизмом защиты.
    """
    outcome = MembershipOutcome()
    scores: list[float] = []
    is_member: list[int] = []

    vectors = np.vstack([members_X, outsiders_X])
    labels = np.concatenate([members_y, outsiders_y])
    flags = np.concatenate([np.ones(len(members_y), int), np.zeros(len(outsiders_y), int)])
    order = np.random.default_rng(seed).permutation(len(flags))

    for position in order:
        vector, true_label, member_flag = vectors[position], labels[position], int(flags[position])
        result = client.query(vector)
        outcome.queried += 1
        if result.status != 200:
            outcome.denied += 1
            continue
        outcome.answered += 1
        if result.probability is not None:
            outcome.with_probability += 1
            confidence = result.probability if true_label == 1 else 1.0 - result.probability
        elif result.label is not None:
            # Огрубление до метки класса оставляет нарушителю один бит:
            # признаком принадлежности остаётся лишь факт верного ответа.
            confidence = 1.0 if result.label == int(true_label) else 0.0
        else:
            continue
        scores.append(float(confidence))
        is_member.append(member_flag)

    if len(set(is_member)) == 2 and len(scores) > 20:
        outcome.auc = float(roc_auc_score(is_member, scores))
    outcome.advantage = abs(outcome.auc - 0.5) * 2.0
    return outcome
