"""Krippendorff's alpha for nominal, ordinal and interval data, with missing values.

Implementation via the coincidence matrix (Krippendorff, *Content Analysis*, ch. 12):

* each unit (item) with ``m_u >= 2`` pairable values contributes every ordered pair of its
  values with weight ``1 / (m_u - 1)``; units with fewer than two values are not pairable;
* ``alpha = 1 - (n - 1) * sum(o_ck * d_ck) / sum(n_c * n_k * d_ck)``.

Distance metrics ``d_ck`` (squared):

* nominal: ``0`` if ``c == k`` else ``1``;
* ordinal: ``(sum_{g=c..k} n_g - (n_c + n_k) / 2) ** 2`` -- uses the marginal frequencies of
  the ranks, *not* their numeric distance;
* interval: ``(v_c - v_k) ** 2`` with the labels' numeric values.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt

Level = Literal["nominal", "ordinal", "interval"]
FloatArray = npt.NDArray[np.float64]


def unit_value_counts(data: npt.ArrayLike, k: int) -> FloatArray:
    """``(n_units, k)`` counts from a ``(n_raters, n_units)`` index matrix (``-1`` = missing)."""
    d = np.asarray(data, dtype=np.int64)
    if d.ndim != 2:
        raise ValueError("reliability data must be 2-D (raters x units)")
    counts = np.zeros((d.shape[1], k), dtype=np.float64)
    for row in d:
        ok = row >= 0
        np.add.at(counts, (np.flatnonzero(ok), row[ok]), 1.0)
    return counts


def unit_coincidences(counts: FloatArray) -> FloatArray:
    """Per-unit coincidence contributions, shape ``(n_units, k*k)``; zero for unpairable units."""
    counts = np.asarray(counts, dtype=np.float64)
    m = counts.sum(axis=1)
    pairable = m >= 2
    weight = np.zeros_like(m)
    weight[pairable] = 1.0 / (m[pairable] - 1.0)
    outer = counts[:, :, None] * counts[:, None, :]
    k = counts.shape[1]
    diag = np.zeros_like(outer)
    idx = np.arange(k)
    diag[:, idx, idx] = counts
    contrib = (outer - diag) * weight[:, None, None]
    return np.asarray(contrib.reshape(counts.shape[0], k * k), dtype=np.float64)


def distance_matrix(
    marginals: FloatArray, level: Level, values: Sequence[float] | None = None
) -> FloatArray:
    k = marginals.shape[0]
    i, j = np.indices((k, k))
    if level == "nominal":
        return np.asarray(i != j, dtype=np.float64)
    if level == "interval":
        v = (
            np.arange(k, dtype=np.float64)
            if values is None
            else np.asarray(values, dtype=np.float64)
        )
        return np.asarray((v[i] - v[j]) ** 2, dtype=np.float64)
    if level == "ordinal":
        cs = np.concatenate([[0.0], np.cumsum(marginals)])
        lo, hi = np.minimum(i, j), np.maximum(i, j)
        between = cs[hi + 1] - cs[lo]  # sum of n_g for g in [lo, hi]
        return np.asarray((between - (marginals[i] + marginals[j]) / 2.0) ** 2, dtype=np.float64)
    raise ValueError(f"unknown level {level!r}")


def alpha_from_coincidence(
    o: FloatArray, level: Level, values: Sequence[float] | None = None
) -> float:
    """Alpha from a (flattened or square) coincidence matrix."""
    o = np.asarray(o, dtype=np.float64)
    k = round(math.sqrt(o.size))
    o = o.reshape(k, k)
    nc = o.sum(axis=0)
    n = nc.sum()
    if n <= 1:
        return math.nan
    d = distance_matrix(nc, level, values)
    expected = float((np.outer(nc, nc) * d).sum())
    if expected <= 1e-12:
        return math.nan
    observed = float((o * d).sum())
    return float(1.0 - (float(n) - 1.0) * observed / expected)


def krippendorff_alpha(
    data: npt.ArrayLike, k: int, level: Level = "nominal", values: Sequence[float] | None = None
) -> float:
    """Alpha for a ``(n_raters, n_units)`` matrix of label indices (``-1`` = missing)."""
    coinc = unit_coincidences(unit_value_counts(data, k)).sum(axis=0)
    return alpha_from_coincidence(coinc, level, values)


def krippendorff_alpha_labels(
    data: Sequence[Sequence[str | None]], labels: Sequence[str], level: Level = "nominal"
) -> float:
    """Alpha for a raters x units matrix of string labels (``None`` = missing)."""
    index = {lbl: i for i, lbl in enumerate(labels)}
    mat = [[index[x] if x is not None else -1 for x in row] for row in data]
    return krippendorff_alpha(mat, len(labels), level)
