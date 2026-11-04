"""Majority label with a documented, deterministic tie-break.

Rule (printed in the Judge Card):

* the most frequent label wins;
* on a tie between labels with equal counts:
  - **nominal** tasks (binary, categorical, pairwise): the tied label that comes first in the
    task's ``labels`` list;
  - **ordinal** tasks: the lower median of the tied labels in scale order (for two tied labels
    that is the lower one, for three it is the middle one).

Ties are counted and reported so the reader knows how often the rule fired.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from judgecal.config import TaskConfig

TIE_BREAK_RULE = (
    "Most frequent label; ties -> first tied label in `labels` order (nominal) or "
    "lower median of the tied labels (ordinal)."
)


def majority_index(
    counts: npt.NDArray[np.integer] | Sequence[int], ordinal: bool
) -> tuple[int, bool]:
    """Index of the majority label from a vector of per-label counts.

    Returns ``(index, was_tie)``; ``(-1, False)`` if all counts are zero.
    """
    c = np.asarray(counts)
    top = int(c.max()) if c.size else 0
    if top == 0:
        return -1, False
    tied = np.flatnonzero(c == top)
    if tied.size == 1:
        return int(tied[0]), False
    if ordinal:
        return int(tied[(tied.size - 1) // 2]), True
    return int(tied[0]), True


def majority_indices(
    counts: npt.NDArray[np.integer], ordinal: bool
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    """Row-wise :func:`majority_index` for an ``(n_items, k)`` count matrix."""
    n = counts.shape[0]
    idx = np.full(n, -1, dtype=np.int64)
    ties = np.zeros(n, dtype=bool)
    for i in range(n):
        idx[i], ties[i] = majority_index(counts[i], ordinal)
    return idx, ties


def majority_label(labels: Sequence[str], task: TaskConfig) -> tuple[str, bool]:
    """Majority of a non-empty list of canonical labels. Returns ``(label, was_tie)``."""
    if not labels:
        raise ValueError("majority of an empty label list is undefined")
    counts = np.zeros(task.k, dtype=np.int64)
    for lbl in labels:
        counts[task.index(lbl)] += 1
    i, tie = majority_index(counts, task.is_ordinal)
    return task.labels[i], tie
