"""Human ceiling: how well do humans agree with each other, and does the judge fit in?

Two comparisons, both needing at least two annotators:

**Leave-one-annotator-out (LOAO).** For each annotator ``h``: the *remaining pool* is every
other annotator, summarised by its majority label per item. On the items where ``h``, the pool
and the judge all have a label, compute agreement(``h``, pool) and agreement(judge, pool). Both
are compared against the *same* pool on the *same* items. The ceiling is the mean over ``h`` of
the human numbers; the judge's comparable number is the mean of the judge numbers.

**Replacement test.** Krippendorff's alpha of the full human pool vs alpha when annotator ``h``
is swapped for the judge (the judge's label takes ``h``'s place on the items ``h`` labelled).
Averaged over ``h``. If alpha barely drops, the judge behaves like another annotator.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

from judgecal.agreement.encode import (
    Encoded,
    PairMetric,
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
    replaced: list[str] = field(default_factory=list)
    pairs_have_ci: bool = True
    pair_point: float = math.nan


def _nanmean(values: list[float]) -> float:
    finite = [v for v in values if math.isfinite(v)]
    return float(np.mean(finite)) if finite else math.nan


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
        plan.derived["ceiling"] = lambda s: _nanmean([s[x] for x in loao_h])
        plan.derived["judge_loao"] = lambda s: _nanmean([s[x] for x in loao_j])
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
        plan.derived["human_pairwise"] = lambda s: _nanmean([s[x] for x in pair_names])
    plan.pair_point = _nanmean(point_values)

    # -- replacement test ---------------------------------------------------------------------------
    plan.stats["alpha_humans"] = pool_alpha_stat(counts, task)
    rep_names: list[str] = []
    for j, ann in enumerate(enc.annotators):
        own = enc.human[:, j]
        if int((own >= 0).sum()) < min_overlap:
            continue
        swapped = counts - onehot(own, enc.k) + onehot(np.where(own >= 0, judge, -1), enc.k)
        name = f"replaced:{ann}"
        plan.stats[name] = pool_alpha_stat(swapped, task)
        rep_names.append(name)
        plan.replaced.append(ann)
    if rep_names:
        plan.derived["alpha_replaced"] = lambda s: _nanmean([s[x] for x in rep_names])
        plan.derived["alpha_drop"] = lambda s: s["alpha_humans"] - s["alpha_replaced"]
    return plan
