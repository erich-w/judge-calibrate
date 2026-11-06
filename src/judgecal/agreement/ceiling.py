"""Human ceiling: how well do humans agree with each other, and does the judge fit in?

Two comparisons, both needing at least two annotators:

**Leave-one-annotator-out (LOAO).** For each annotator ``h``: the *remaining pool* is every
other annotator, summarised by its majority label per item. On the items where ``h``, the pool
and the judge all have a label, compute agreement(``h``, pool) and agreement(judge, pool). Both
are compared against the *same* pool on the *same* items. The ceiling is the mean over ``h`` of
the human numbers; the judge's comparable number is the mean of the judge numbers.

The mean over annotators is weighted by items, so an annotator with
six items does not count as much as one with two hundred (this matters on sparse panels).

**Replacement test.** Krippendorff's alpha of the human pool vs alpha when, on each item, one
human label is swapped for the judge's. The swap is taken in expectation over the item's
labellers, so it needs no random draw. It works per item rather than per annotator on purpose:
swapping one whole annotator out of a sparse panel touches few items, and the drop would be
near zero by construction whatever the judge did. If alpha barely drops, the judge behaves
like another annotator. Both alphas use the same items (those with a judge label).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from judgecal.agreement.alpha import alpha_from_coincidence, unit_coincidences
from judgecal.agreement.encode import (
    Encoded,
    FloatArray,
    IntArray,
    PairMetric,
    alpha_level,
    onehot,
    pair_stat,
    pool_alpha_stat,
)
from judgecal.majority import majority_indices
from judgecal.stats import AdditiveStat

MAX_PAIRS_WITH_CI = 300


@dataclass
class CeilingPlan:
    """Additive statistics and derived combinations needed for the human ceiling."""

    stats: dict[str, AdditiveStat] = field(default_factory=dict)
    derived: dict[str, Callable[[Mapping[str, float]], float]] = field(default_factory=dict)
    loao_annotators: list[tuple[str, int]] = field(default_factory=list)  # (annotator, n items)
    pairs: list[tuple[str, str, int]] = field(default_factory=list)
    pairs_have_ci: bool = True
    pair_point: float = math.nan


def _weighted_mean(values: Sequence[float], weights: Sequence[int]) -> float:
    """Weighted mean of the defined values (an annotator's kappa can be undefined)."""
    pairs = [(v, w) for v, w in zip(values, weights, strict=True) if math.isfinite(v)]
    total = sum(w for _, w in pairs)
    return sum(v * w for v, w in pairs) / total if total else math.nan


def swapped_coincidences(counts: FloatArray, judge: IntArray) -> FloatArray:
    """Per-item coincidences with one human label swapped for the judge's, in expectation.

    Each labeller of an item is equally likely to be the one replaced. Items with no judge label
    or fewer than two human labels contribute nothing.
    """
    n, k = counts.shape
    out = np.zeros((n, k * k), dtype=np.float64)
    m = counts.sum(axis=1)
    ok = (judge >= 0) & (m >= 2)
    judge_hot = onehot(judge, k)
    for c in range(k):
        mask = ok & (counts[:, c] > 0)
        if not mask.any():
            continue
        swapped = counts[mask] + judge_hot[mask]
        swapped[:, c] -= 1.0
        out[mask] += (counts[mask, c] / m[mask])[:, None] * unit_coincidences(swapped)
    return out


def plan_ceiling(enc: Encoded, metric: PairMetric, min_overlap: int) -> CeilingPlan | None:
    """Build the ceiling statistics; ``None`` if there are fewer than two annotators."""
    r = len(enc.annotators)
    if r < 2:
        return None
    plan = CeilingPlan()
    task = enc.task
    counts = enc.counts
    judge = enc.judge

    # -- leave-one-annotator-out --------------------------------------------------------------
    loao_h: list[str] = []
    loao_j: list[str] = []
    for j, ann in enumerate(enc.annotators):
        own = enc.human[:, j]
        rest_counts = counts - onehot(own, enc.k)
        rest_maj, _ = majority_indices(rest_counts.astype(np.int64), task.is_ordinal)
        mask = (own >= 0) & (rest_maj >= 0) & (judge >= 0)
        n_items = int(mask.sum())
        if n_items < min_overlap:
            continue
        a = np.where(mask, own, -1)
        b = np.where(mask, rest_maj, -1)
        jj = np.where(mask, judge, -1)
        plan.stats[f"loao_h:{ann}"] = pair_stat(a, b, task, metric)
        plan.stats[f"loao_j:{ann}"] = pair_stat(jj, b, task, metric)
        loao_h.append(f"loao_h:{ann}")
        loao_j.append(f"loao_j:{ann}")
        plan.loao_annotators.append((ann, n_items))

    if loao_h:
        loao_w = [n for _, n in plan.loao_annotators]
        plan.derived["ceiling"] = lambda s: _weighted_mean([s[x] for x in loao_h], loao_w)
        plan.derived["judge_loao"] = lambda s: _weighted_mean([s[x] for x in loao_j], loao_w)
        plan.derived["loao_diff"] = lambda s: s["judge_loao"] - s["ceiling"]

    # -- human-human pairwise agreement ------------------------------------------------------------
    pair_names: list[str] = []
    candidate_pairs = []
    for (j1, a1), (j2, a2) in itertools.combinations(enumerate(enc.annotators), 2):
        overlap = int(((enc.human[:, j1] >= 0) & (enc.human[:, j2] >= 0)).sum())
        if overlap >= min_overlap:
            candidate_pairs.append((j1, a1, j2, a2, overlap))
    plan.pairs_have_ci = len(candidate_pairs) <= MAX_PAIRS_WITH_CI
    point_values = []
    pair_w = [c[4] for c in candidate_pairs]
    for j1, a1, j2, a2, overlap in candidate_pairs:
        plan.pairs.append((a1, a2, overlap))
        stat = pair_stat(enc.human[:, j1], enc.human[:, j2], task, metric)
        if plan.pairs_have_ci:
            name = f"pair:{a1}|{a2}"
            plan.stats[name] = stat
            pair_names.append(name)
        else:
            point_values.append(stat.fn(stat.features.sum(axis=0)))
    if pair_names:
        plan.derived["human_pairwise"] = lambda s: _weighted_mean(
            [s[x] for x in pair_names], pair_w
        )
    if point_values:
        plan.pair_point = _weighted_mean(point_values, pair_w)

    # -- replacement test ---------------------------------------------------------------------
    plan.stats["alpha_humans"] = pool_alpha_stat(counts, task)
    scored = judge >= 0
    plan.stats["alpha_humans_scored"] = pool_alpha_stat(counts * scored[:, None], task)
    level = alpha_level(task)

    def alpha_fn(t: FloatArray) -> float:
        return alpha_from_coincidence(t, level)

    plan.stats["alpha_replaced"] = AdditiveStat(swapped_coincidences(counts, judge), alpha_fn)
    plan.derived["alpha_drop"] = lambda s: s["alpha_humans_scored"] - s["alpha_replaced"]
    return plan
