"""Cohen's kappa (unweighted, linear and quadratic weighted).

``kappa = 1 - sum(W * O) / sum(W * E)`` where ``O`` is the observed joint distribution, ``E``
the product of the marginals and ``W`` the disagreement weights (``1 - I`` for unweighted,
``|i - j|`` linear, ``(i - j)^2`` quadratic). Indices are positions in the task's declared
label order, so ``"10"`` sorts after ``"2"`` on a numeric scale.

When the expected disagreement is zero (both raters used a single, identical label; expected
agreement = 1) kappa is undefined: we return NaN and emit a :class:`JudgeCalWarning`.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt

from judgecal.errors import JudgeCalWarning

Weights = Literal["linear", "quadratic"] | None


def weight_matrix(k: int, weights: Weights) -> npt.NDArray[np.float64]:
    i, j = np.indices((k, k))
    if weights is None:
        return np.asarray(i != j, dtype=np.float64)
    if weights == "linear":
        return np.asarray(np.abs(i - j), dtype=np.float64)
    if weights == "quadratic":
        return np.asarray((i - j) ** 2, dtype=np.float64)
    raise ValueError(f"unknown weights {weights!r}")


def confusion_counts(a: npt.ArrayLike, b: npt.ArrayLike, k: int) -> npt.NDArray[np.float64]:
    """``k x k`` counts with rows = ``a`` and columns = ``b``; negative indices are skipped."""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    ok = (a >= 0) & (b >= 0)
    flat = np.bincount(a[ok] * k + b[ok], minlength=k * k)
    return flat.reshape(k, k).astype(np.float64)


def kappa_from_confusion(
    cm: npt.NDArray[np.float64], weights: Weights = None, *, warn: bool = True
) -> float:
    cm = np.asarray(cm, dtype=np.float64)
    n = cm.sum()
    if n <= 0:
        return math.nan
    k = cm.shape[0]
    w = weight_matrix(k, weights)
    observed = cm / n
    expected = np.outer(cm.sum(axis=1), cm.sum(axis=0)) / (n * n)
    denom = float((w * expected).sum())
    if denom <= 1e-15:
        if warn:
            warnings.warn(
                "Cohen's kappa is undefined (expected agreement = 1: both raters used one "
                "identical label); returning NaN.",
                JudgeCalWarning,
                stacklevel=2,
            )
        return math.nan
    return float(1.0 - (w * observed).sum() / denom)


def cohen_kappa(
    a: Sequence[str],
    b: Sequence[str],
    labels: Sequence[str],
    weights: Weights = None,
) -> float:
    """Cohen's kappa between two raters' labels (pairs where either is ``None`` are dropped)."""
    if len(a) != len(b):
        raise ValueError("rater sequences must have equal length")
    index = {lbl: i for i, lbl in enumerate(labels)}
    ai = [index[x] if x is not None else -1 for x in a]
    bi = [index[x] if x is not None else -1 for x in b]
    return kappa_from_confusion(confusion_counts(ai, bi, len(labels)), weights)
