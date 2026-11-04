"""Rank correlations and signed error for ordinal labels."""

from __future__ import annotations

import math
import warnings

import numpy as np
import numpy.typing as npt


def _valid(
    x: npt.ArrayLike, y: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    return a[ok], b[ok]


def spearman(x: npt.ArrayLike, y: npt.ArrayLike) -> float:
    """Spearman's rho (average ranks for ties); NaN if either side is constant or n < 3."""
    from scipy.stats import rankdata

    a, b = _valid(x, y)
    if a.size < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return math.nan
    ra, rb = rankdata(a), rankdata(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def kendall_tau(x: npt.ArrayLike, y: npt.ArrayLike) -> float:
    """Kendall's tau-b; NaN if either side is constant or n < 3."""
    from scipy.stats import kendalltau

    a, b = _valid(x, y)
    if a.size < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return math.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(kendalltau(a, b).statistic)


def mean_signed_error(judge: npt.ArrayLike, human: npt.ArrayLike) -> float:
    """Mean of ``judge - human``: > 0 means the judge is more lenient than humans."""
    a, b = _valid(judge, human)
    return float(np.mean(a - b)) if a.size else math.nan
