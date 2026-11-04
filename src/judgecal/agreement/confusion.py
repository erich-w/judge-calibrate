"""Confusion matrix and per-class precision / recall (human = truth, judge = prediction)."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict

from judgecal.agreement.kappa import confusion_counts


class ClassStats(BaseModel):
    model_config = ConfigDict(frozen=True)

    label: str
    precision: float | None
    recall: float | None
    support: int


class Confusion(BaseModel):
    """Rows: majority human label. Columns: judge label."""

    model_config = ConfigDict(frozen=True)

    labels: tuple[str, ...]
    matrix: tuple[tuple[int, ...], ...]
    per_class: tuple[ClassStats, ...]


def confusion(
    human_idx: npt.ArrayLike, judge_idx: npt.ArrayLike, labels: tuple[str, ...]
) -> Confusion:
    cm = confusion_counts(human_idx, judge_idx, len(labels))
    per_class = []
    for i, lbl in enumerate(labels):
        tp = cm[i, i]
        pred = cm[:, i].sum()
        support = cm[i, :].sum()
        precision = float(tp / pred) if pred > 0 else math.nan
        recall = float(tp / support) if support > 0 else math.nan
        per_class.append(
            ClassStats(
                label=lbl,
                precision=None if math.isnan(precision) else precision,
                recall=None if math.isnan(recall) else recall,
                support=int(support),
            )
        )
    matrix = tuple(tuple(int(x) for x in row) for row in np.asarray(cm, dtype=np.int64))
    return Confusion(labels=labels, matrix=matrix, per_class=tuple(per_class))
