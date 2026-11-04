"""Integer encoding of a dataset plus builders for additive (bootstrap-friendly) statistics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from judgecal.agreement.alpha import alpha_from_coincidence, unit_coincidences
from judgecal.agreement.kappa import kappa_from_confusion
from judgecal.config import TaskConfig
from judgecal.data import Dataset
from judgecal.majority import majority_indices
from judgecal.stats import AdditiveStat

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
PairMetric = Literal["kappa", "alpha"]


@dataclass
class Encoded:
    """Items that have at least one human label, as integer label indices (``-1`` = missing)."""

    task: TaskConfig
    item_ids: list[str]
    annotators: list[str]
    human: IntArray  # (n_items, n_annotators)
    judge: IntArray  # (n_items,)
    judge_unparseable: npt.NDArray[np.bool_]  # judge record exists but label is None
    counts: FloatArray  # (n_items, k) human label counts
    majority: IntArray  # (n_items,)
    ties: npt.NDArray[np.bool_]
    values: FloatArray  # numeric value per label index
    mean_human: FloatArray  # (n_items,) mean numeric human score

    @property
    def n(self) -> int:
        return len(self.item_ids)

    @property
    def k(self) -> int:
        return self.task.k


def encode(dataset: Dataset, judge_labels: dict[str, str | None]) -> Encoded:
    task = dataset.task
    by_item = dataset.human_by_item()
    item_ids = sorted(by_item)
    annotators = dataset.annotators
    a_index = {a: j for j, a in enumerate(annotators)}
    n, r, k = len(item_ids), len(annotators), task.k
    human = np.full((n, r), -1, dtype=np.int64)
    judge = np.full(n, -1, dtype=np.int64)
    unparseable = np.zeros(n, dtype=bool)
    for i, item in enumerate(item_ids):
        for ann, lbl in by_item[item].items():
            human[i, a_index[ann]] = task.index(lbl)
        if item in judge_labels:
            jl = judge_labels[item]
            if jl is None:
                unparseable[i] = True
            else:
                judge[i] = task.index(jl)
    counts = np.zeros((n, k), dtype=np.float64)
    for j in range(r):
        ok = human[:, j] >= 0
        np.add.at(counts, (np.flatnonzero(ok), human[ok, j]), 1.0)
    maj, ties = majority_indices(counts.astype(np.int64), task.is_ordinal)
    values = np.asarray(task.numeric_values(), dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_h = (counts @ values) / counts.sum(axis=1)
    return Encoded(
        task=task,
        item_ids=item_ids,
        annotators=annotators,
        human=human,
        judge=judge,
        judge_unparseable=unparseable,
        counts=counts,
        majority=maj,
        ties=ties,
        values=values,
        mean_human=mean_h,
    )


def onehot_pairs(a: IntArray, b: IntArray, k: int) -> FloatArray:
    """``(n, k*k)`` one-hot of the pair ``(a_i, b_i)``; all-zero rows where either is missing."""
    out = np.zeros((a.shape[0], k * k), dtype=np.float64)
    ok = (a >= 0) & (b >= 0)
    out[np.flatnonzero(ok), a[ok] * k + b[ok]] = 1.0
    return out


def onehot(a: IntArray, k: int) -> FloatArray:
    out = np.zeros((a.shape[0], k), dtype=np.float64)
    ok = a >= 0
    out[np.flatnonzero(ok), a[ok]] = 1.0
    return out


def kappa_weights(task: TaskConfig) -> Literal["quadratic"] | None:
    return "quadratic" if task.is_ordinal else None


def alpha_level(task: TaskConfig) -> Literal["ordinal", "nominal"]:
    return "ordinal" if task.is_ordinal else "nominal"


def pair_stat(a: IntArray, b: IntArray, task: TaskConfig, metric: PairMetric) -> AdditiveStat:
    """Agreement between two label vectors as an additive statistic (kappa or 2-rater alpha)."""
    k = task.k
    if metric == "kappa":
        weights = kappa_weights(task)

        def kappa_fn(t: FloatArray) -> float:
            return kappa_from_confusion(t.reshape(k, k), weights, warn=False)

        return AdditiveStat(onehot_pairs(a, b, k), kappa_fn)
    level = alpha_level(task)

    def alpha_fn(t: FloatArray) -> float:
        return alpha_from_coincidence(t, level)

    return AdditiveStat(onehot_pairs(a, b, k) + onehot_pairs(b, a, k), alpha_fn)


def pool_alpha_stat(counts: FloatArray, task: TaskConfig) -> AdditiveStat:
    """Krippendorff's alpha of a pool of raters given per-item label counts."""
    level = alpha_level(task)

    def alpha_fn(t: FloatArray) -> float:
        return alpha_from_coincidence(t, level)

    return AdditiveStat(unit_coincidences(counts), alpha_fn)


def ratio_stat(numer: FloatArray, valid: npt.NDArray[np.bool_]) -> AdditiveStat:
    """Mean of ``numer`` over valid items."""
    feats = np.stack([np.where(valid, numer, 0.0), valid.astype(np.float64)], axis=1)

    def fn(t: FloatArray) -> float:
        return float(t[0] / t[1]) if t[1] > 0 else math.nan

    return AdditiveStat(feats, fn)
