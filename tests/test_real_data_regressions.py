"""Regressions found by running on the real MT-Bench data (sparse panel, decisive judge)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from judgecal.agreement import analyze_agreement
from judgecal.agreement.ceiling import _weighted_mean, swapped_coincidences
from judgecal.config import AgreementConfig, ProbeConfig, TaskConfig
from judgecal.data import Dataset, HumanLabel, Item, JudgeRecord
from judgecal.probes import self_preference_from_labels
from judgecal.probes.base import no_effect_advice
from judgecal.stats import Estimate

FAST = AgreementConfig(n_bootstrap=200)


def _sparse_panel(judge_noise: float) -> Dataset:
    """40 annotators, 3 labels per item, each annotator on few items; humans mostly agree."""
    rng = np.random.default_rng(0)
    task = TaskConfig(label_type="categorical", labels=["x", "y", "z"])
    labels = task.labels
    human, judge, items = [], [], {}
    for i in range(400):
        iid = f"i{i}"
        items[iid] = Item(iid, "p", "r")
        truth = labels[i % 3]
        for a in rng.choice(40, size=3, replace=False):
            vote = truth if rng.random() < 0.9 else labels[int(rng.integers(3))]
            human.append(HumanLabel(iid, f"h{a}", vote))
        vote = truth if rng.random() >= judge_noise else labels[int(rng.integers(3))]
        judge.append(JudgeRecord(iid, "j", vote))
    return Dataset(task=task, items=items, human=human, judge=judge)


def test_replacement_test_is_not_degenerate_on_sparse_panels() -> None:
    bad = analyze_agreement(_sparse_panel(judge_noise=1.0), config=FAST).ceiling
    good = analyze_agreement(_sparse_panel(judge_noise=0.1), config=FAST).ceiling
    assert bad is not None and good is not None
    # A random judge in place of one label per item must visibly lower alpha, however thinly
    # each annotator is spread.
    assert (bad.alpha_drop.ci_low or 0) > 0.15
    assert abs(good.alpha_drop.value or 1) < 0.05


def test_replacement_rows_share_one_scope() -> None:
    ds = _sparse_panel(judge_noise=0.5)
    ds.judge = ds.judge[:100]  # the judge scored only part of the items
    c = analyze_agreement(ds, config=FAST).ceiling
    assert c is not None
    assert c.alpha_humans.value is not None and c.alpha_replaced.value is not None
    assert c.alpha_drop.value == pytest.approx(c.alpha_humans.value - c.alpha_replaced.value)


def test_passing_shift_probe_says_when_it_is_inconclusive() -> None:
    narrow = Estimate(value=0.0, ci_low=-0.02, ci_high=0.03)
    wide = Estimate(value=-0.05, ci_low=-1.05, ci_high=0.39)
    assert no_effect_advice(narrow, 0.1) == "No action needed."
    assert no_effect_advice(wide, 0.1).startswith("Inconclusive")


def test_swapped_coincidences_by_hand() -> None:
    # One item: labels (0, 0, 1), judge says 1. Swapping one 0 (p = 2/3) gives (0, 1, 1); swapping
    # the 1 (p = 1/3) leaves (0, 0, 1).
    counts = np.array([[2.0, 1.0]])
    out = swapped_coincidences(counts, np.array([1])).reshape(2, 2)
    # (0,1,1) has coincidences [[0,1],[1,1]]; (0,0,1) has [[1,1],[1,0]] (each pair weight 1/2).
    expected = (2 / 3) * np.array([[0.0, 1.0], [1.0, 1.0]]) + (1 / 3) * np.array(
        [[1.0, 1.0], [1.0, 0.0]]
    )
    np.testing.assert_allclose(out, expected)
    # No judge label, or a single human label: nothing is pairable.
    assert swapped_coincidences(counts, np.array([-1])).sum() == 0
    assert swapped_coincidences(np.array([[1.0, 0.0]]), np.array([1])).sum() == 0


def test_annotator_mean_is_weighted_and_skips_undefined() -> None:
    assert _weighted_mean([0.8, 0.2], [90, 10]) == pytest.approx(0.74)
    assert _weighted_mean([0.8, math.nan], [1, 100]) == pytest.approx(0.8)
    assert math.isnan(_weighted_mean([math.nan], [1]))


def test_decisive_unbiased_judge_is_not_self_preferring() -> None:
    """A judge sharper than humans (no ties) favours every strong model, not just its own."""
    task = TaskConfig(label_type="pairwise")
    items, human, labels = [], {}, {}
    patterns = (["A", "A", "tie"], ["A", "A", "B"], ["A", "tie", "tie"])
    for i in range(400):
        iid = f"i{i}"
        own_strong = i % 2 == 0
        k = i // 2
        # Half the items: a strong own-family model in position A. Half: an equally strong
        # model from another family. The judge picks the sign of the human preference either way.
        items.append(
            Item(
                iid,
                "p",
                "a",
                response_b="b",
                generator="alpha" if own_strong else "beta",
                generator_b="gamma",
            )
        )
        votes = patterns[k % 3]  # the same human pattern in both groups
        human[iid] = votes
        score = sum({"A": 1, "B": -1, "tie": 0}[v] for v in votes)
        labels[iid] = "A" if score > 0 else "B" if score < 0 else "tie"
    res = self_preference_from_labels(
        items, human, labels, task, ProbeConfig(n_bootstrap=200, judge_family="alpha")
    )
    assert res.details["unadjusted_gap"] > 0.25  # what the old, uncontrolled number would report
    assert res.details["control_amplification"] > 1.2  # the judge amplifies human preference
    assert res.status == "PASS", res.summary
    assert res.headline is not None
    assert res.headline.value == pytest.approx(0.0, abs=0.1)
