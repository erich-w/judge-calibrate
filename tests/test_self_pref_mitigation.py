from __future__ import annotations

import numpy as np
import pytest

from judgecal.config import AgreementConfig, ProbeConfig
from judgecal.data import Dataset
from judgecal.judges import SimulatedJudge, judge_items
from judgecal.mitigation import MajorityVoteJudge, SwapAggregatedJudge, compare_mitigations
from judgecal.probes import run_probes, self_preference_from_labels
from judgecal.probes.base import swapped_item
from judgecal.probes.self_pref import run_self_preference_probe
from judgecal.synthetic import make_synthetic_dataset

CFG = ProbeConfig(sample_size=400, n_bootstrap=300, judge_family="alpha")
FAST = AgreementConfig(n_bootstrap=100)


@pytest.fixture(scope="module")
def ordinal() -> Dataset:
    return make_synthetic_dataset("ordinal", n_items=400, seed=21)


@pytest.fixture(scope="module")
def pairwise() -> Dataset:
    return make_synthetic_dataset("pairwise", n_items=400, seed=22)


def _expected_gap(ds: Dataset, bias: float) -> float:
    """Expected own-minus-other residual of the simulated ordinal judge (with clipping)."""
    task, human = ds.task, ds.human_labels_per_item()
    own, other = [], []
    for it in ds.items.values():
        s = np.mean([task.index(x) for x in human[it.item_id]])
        if "alpha" in (it.generator or ""):
            own.append(min(s + bias, task.k - 1) - s)
        else:
            other.append(0.0)
    return float(np.mean(own) - np.mean(other))


def test_self_preference_clean_passes(ordinal: Dataset) -> None:
    judge = SimulatedJudge.from_dataset(ordinal, noise=0.4)
    res = run_self_preference_probe(
        judge, list(ordinal.items.values()), ordinal.task, CFG, ordinal.human_labels_per_item()
    )
    assert res.status == "PASS"


def test_self_preference_is_recovered_ordinal(ordinal: Dataset) -> None:
    bias = 0.5
    judge = SimulatedJudge.from_dataset(ordinal, self_preference=bias, family="alpha")
    res = run_self_preference_probe(
        judge, list(ordinal.items.values()), ordinal.task, CFG, ordinal.human_labels_per_item()
    )
    assert res.status in {"WARN", "FAIL"}
    assert res.headline is not None and res.headline.value is not None
    assert res.headline.value == pytest.approx(_expected_gap(ordinal, bias), abs=0.08)
    by_gen = res.details["mean_residual_by_generator"]
    assert by_gen["alpha-large"]["mean"] > by_gen["gamma-7b"]["mean"]


def test_self_preference_pairwise_and_offline(pairwise: Dataset) -> None:
    judge = SimulatedJudge.from_dataset(pairwise, self_preference=0.6, family="alpha")
    items = list(pairwise.items.values())
    labels = {r.item_id: r.label for r in judge_items(judge, items, pairwise.task)}
    res = self_preference_from_labels(
        items, pairwise.human_labels_per_item(), labels, pairwise.task, CFG
    )
    assert res.status in {"WARN", "FAIL"}
    assert (res.headline.value or 0) > 0.3  # type: ignore[union-attr]
    clean = SimulatedJudge.from_dataset(pairwise)
    labels = {r.item_id: r.label for r in judge_items(clean, items, pairwise.task)}
    res = self_preference_from_labels(
        items, pairwise.human_labels_per_item(), labels, pairwise.task, CFG
    )
    assert res.status == "PASS"


def test_self_preference_skips(ordinal: Dataset) -> None:
    judge = SimulatedJudge.from_dataset(ordinal)
    no_family = ProbeConfig(sample_size=50)
    res = run_self_preference_probe(
        judge,
        list(ordinal.items.values()),
        ordinal.task,
        no_family,
        ordinal.human_labels_per_item(),
    )
    assert res.status == "SKIP"
    cat = make_synthetic_dataset("categorical", n_items=50)
    assert self_preference_from_labels([], {}, {}, cat.task, CFG).status == "SKIP"
    with pytest.raises(ValueError, match="human labels"):
        run_probes(judge, list(ordinal.items.values()), ordinal.task, ["self_preference"], CFG)


def test_swap_aggregated_judge_is_order_symmetric(pairwise: Dataset) -> None:
    base = SimulatedJudge.from_dataset(pairwise, position_bias=0.4)
    agg = SwapAggregatedJudge(base)
    for it in list(pairwise.items.values())[:100]:
        a = agg.judge(it, pairwise.task).label
        b = agg.judge(swapped_item(it), pairwise.task).label
        assert a == {"A": "B", "B": "A"}.get(b or "", b)
    out = agg.judge(next(iter(pairwise.items.values())), pairwise.task)
    assert out.usage.calls == 2
    assert agg.judge_id.endswith("+swap")


def test_majority_vote_judge_reduces_instability(ordinal: Dataset) -> None:
    base = SimulatedJudge.from_dataset(ordinal, instability=0.3)
    vote = MajorityVoteJudge(base, 7)
    items = list(ordinal.items.values())[:150]
    changed_base = np.mean(
        [
            base.judge(i, ordinal.task, run=0).label != base.judge(i, ordinal.task, run=1).label
            for i in items
        ]
    )
    changed_vote = np.mean(
        [
            vote.judge(i, ordinal.task, run=0).label != vote.judge(i, ordinal.task, run=1).label
            for i in items
        ]
    )
    assert changed_vote < changed_base / 2
    assert vote.judge(items[0], ordinal.task).usage.calls == 7
    with pytest.raises(ValueError, match="n must be"):
        MajorityVoteJudge(base, 0)


def test_compare_mitigations(pairwise: Dataset) -> None:
    judge = SimulatedJudge.from_dataset(pairwise, position_bias=0.3, instability=0.2)
    cfg = ProbeConfig(sample_size=120, n_bootstrap=100)
    res = compare_mitigations(
        judge,
        list(pairwise.items.values()),
        pairwise.task,
        pairwise.human,
        agreement_config=FAST,
        probe_config=cfg,
    )
    names = [(m.name, m.metric) for m in res]
    assert ("Order swap + aggregate", "position flip rate") in names
    flip = next(m for m in res if m.metric == "position flip rate")
    assert flip.after.value == pytest.approx(0.0)
    assert (flip.before.value or 0) > 0.15
    vote = next(m for m in res if m.name.startswith("Majority") and "disagree" in m.metric)
    assert (vote.after.value or 0) < (vote.before.value or 0)
