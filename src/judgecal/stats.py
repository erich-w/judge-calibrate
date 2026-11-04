"""Statistics helpers: point estimates with bootstrap CIs, paired and binomial tests.

Bootstrap CIs resample **items** (never individual labels): every label of a resampled item
travels with it. Resamples are represented as integer multiplicity vectors (how often each item
is drawn), which lets additive statistics be bootstrapped with one matrix product.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict

from judgecal.errors import JudgeCalWarning

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

__all__ = [
    "Estimate",
    "JudgeCalWarning",
    "binomial_test",
    "bootstrap_weights",
    "percentile_ci",
    "wilcoxon_signed_rank",
]


def _finite(x: float | None) -> float | None:
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


class Estimate(BaseModel):
    """A point estimate with a bootstrap percentile CI. ``None`` means undefined (e.g. n = 0)."""

    model_config = ConfigDict(frozen=True)

    value: float | None
    ci_low: float | None = None
    ci_high: float | None = None
    n: int = 0

    @classmethod
    def from_samples(
        cls, value: float | None, samples: FloatArray | None, level: float, n: int
    ) -> Estimate:
        v = _finite(value)
        if v is None or samples is None or samples.size == 0:
            return cls(value=v, n=n)
        lo, hi = percentile_ci(samples, level)
        return cls(value=v, ci_low=lo, ci_high=hi, n=n)

    def fmt(self, digits: int = 2, signed: bool = False) -> str:
        """``0.62 [0.55, 0.69]``; ``n/a`` when undefined."""
        if self.value is None:
            return "n/a"
        spec = f"{'+' if signed else ''}.{digits}f"
        out = format(self.value, spec)
        if self.ci_low is not None and self.ci_high is not None:
            out += f" [{format(self.ci_low, spec)}, {format(self.ci_high, spec)}]"
        return out


def percentile_ci(samples: FloatArray, level: float) -> tuple[float | None, float | None]:
    """Percentile interval of the finite bootstrap samples.

    Returns ``(None, None)`` if fewer than half of the resamples gave a defined statistic (the
    interval would describe an unrepresentative subset).
    """
    finite = samples[np.isfinite(samples)]
    if finite.size == 0 or finite.size < 0.5 * samples.size:
        return None, None
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(finite, [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def bootstrap_weights(n: int, n_resamples: int, seed: int, batch: int = 250) -> Iterator[IntArray]:
    """Yield batches of item multiplicities, shape ``(batch, n)``; each row sums to ``n``."""
    rng = np.random.default_rng(seed)
    if n == 0:
        return
    p = np.full(n, 1.0 / n)
    done = 0
    while done < n_resamples:
        size = min(batch, n_resamples - done)
        yield rng.multinomial(n, p, size=size).astype(np.int64)
        done += size


@dataclass
class AdditiveStat:
    """A statistic that is a function of per-item feature sums: ``fn(sum_i w_i * F[i])``."""

    features: FloatArray  # (n_items, d)
    fn: Callable[[FloatArray], float]


def bootstrap_additive(
    stats: Mapping[str, AdditiveStat],
    n: int,
    n_resamples: int,
    seed: int,
    derived: Mapping[str, Callable[[Mapping[str, float]], float]] | None = None,
) -> tuple[dict[str, float], dict[str, FloatArray]]:
    """Point estimates and bootstrap samples for additive (and derived) statistics.

    ``derived`` statistics are computed per resample from the additive ones, so their CI
    accounts for the correlation between components (e.g. a paired difference).
    """
    names = list(stats)
    if names:
        big = np.concatenate([stats[k].features for k in names], axis=1)
    else:
        big = np.zeros((n, 0))
    bounds = np.cumsum([0] + [stats[k].features.shape[1] for k in names])
    derived = derived or {}

    def evaluate(totals: FloatArray) -> dict[str, float]:
        out: dict[str, float] = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", JudgeCalWarning)
            for j, k in enumerate(names):
                out[k] = stats[k].fn(totals[bounds[j] : bounds[j + 1]])
            for k, f in derived.items():
                out[k] = f(out)
        return out

    point = evaluate(big.sum(axis=0))
    all_names = names + list(derived)
    samples: dict[str, list[float]] = {k: [] for k in all_names}
    for w in bootstrap_weights(n, n_resamples, seed):
        totals = w.astype(np.float64) @ big
        for row in totals:
            res = evaluate(row)
            for k in all_names:
                samples[k].append(res[k])
    return point, {k: np.asarray(v, dtype=np.float64) for k, v in samples.items()}


def bootstrap_generic(
    fn: Callable[[IntArray], float], n: int, n_resamples: int, seed: int
) -> FloatArray:
    """Bootstrap a non-additive statistic; ``fn`` receives resampled item indices."""
    out: list[float] = []
    base = np.arange(n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for w in bootstrap_weights(n, n_resamples, seed):
            for row in w:
                out.append(fn(np.repeat(base, row)))
    return np.asarray(out, dtype=np.float64)


def bootstrap_mean(values: FloatArray, n_resamples: int, seed: int, level: float) -> Estimate:
    """Mean with an item-bootstrap CI (ignores NaN entries)."""
    values = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(values)
    feats = np.stack([np.where(ok, values, 0.0), ok.astype(np.float64)], axis=1)

    def ratio(t: FloatArray) -> float:
        return float(t[0] / t[1]) if t[1] > 0 else math.nan

    point, samples = bootstrap_additive(
        {"m": AdditiveStat(feats, ratio)}, len(values), n_resamples, seed
    )
    return Estimate.from_samples(point["m"], samples["m"], level, int(ok.sum()))


def wilcoxon_signed_rank(diffs: FloatArray) -> float:
    """Two-sided p-value of the paired Wilcoxon signed-rank test (1.0 if all diffs are zero)."""
    from scipy.stats import wilcoxon

    d = np.asarray(diffs, dtype=np.float64)
    d = d[np.isfinite(d)]
    if d.size == 0 or np.all(d == 0):
        return 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
    p = float(res.pvalue)
    return p if math.isfinite(p) else 1.0


def binomial_test(successes: int, n: int, p: float = 0.5) -> float:
    """Two-sided exact binomial test p-value (1.0 if n == 0)."""
    from scipy.stats import binomtest

    if n == 0:
        return 1.0
    return float(binomtest(successes, n, p, alternative="two-sided").pvalue)
