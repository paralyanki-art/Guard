"""Защитное преобразование отклика модели (output guard).

Второй контур паттерна. Даже если обращение пропущено, объём информации,
который нарушитель извлекает из одного ответа, ограничивается:

* ``QUANTIZE``   — вероятность округляется до шага ``q`` и зашумляется
  аддитивным шумом Лапласа; это разрушает точные значения апостериорной
  вероятности, на которых строится атака инверсии модели и атака определения
  принадлежности записи обучающей выборке;
* ``LABEL_ONLY`` — возвращается только метка класса, то есть ровно один бит
  информации на обращение, что кратно повышает стоимость построения суррогата.

Преобразование не затрагивает саму модель и обучающие данные, поэтому может
применяться к любому приложению, отдающему оценку вероятности.
"""

from __future__ import annotations

import numpy as np

from pattern_guard.common.schemas import GuardMode


def apply_guard(
    probability: float,
    mode: GuardMode,
    quantization_step: float = 0.05,
    noise_scale: float = 0.03,
    rng: np.random.Generator | None = None,
) -> tuple[int, float | None]:
    """Применяет защитное преобразование и возвращает (метка, вероятность).

    Метка класса всегда вычисляется по исходной вероятности: огрубление
    не должно искажать функциональность приложения для добросовестного
    пользователя, а только снижать информативность отклика.
    """
    label = int(probability >= 0.5)

    if mode is GuardMode.LABEL_ONLY:
        return label, None

    if mode is GuardMode.QUANTIZE:
        generator = rng or np.random.default_rng()
        noisy = probability + generator.laplace(0.0, max(noise_scale, 1e-9))
        step = max(quantization_step, 1e-9)
        quantized = round(noisy / step) * step
        return label, float(min(1.0, max(0.0, quantized)))

    return label, float(probability)
