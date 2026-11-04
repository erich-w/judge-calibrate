from __future__ import annotations

import numpy as np

from judgecal.config import TaskConfig
from judgecal.data import Item
from judgecal.judges import Judge, SimulatedJudge, judge_items
from judgecal.synthetic import make_synthetic_dataset


def test_is_a_judge() -> None:
    ds = make_synthetic_dataset("ordinal", n_items=10)
    assert isinstance(SimulatedJudge.from_dataset(ds), Judge)


def test_deterministic_and_run_independent_when_clean() -> None:
    ds = make_synthetic_dataset("ordinal", n_items=50)
    j1 = SimulatedJudge.from_dataset(ds, noise=0.5, seed=3)
    j2 = SimulatedJudge.from_dataset(ds, noise=0.5, seed=3)
    for item in ds.items.values():
        a = j1.judge(item, ds.task).label
        assert a == j2.judge(item, ds.task).label
        assert a == j1.judge(item, ds.task, run=4).label


def test_clean_ordinal_judge_tracks_humans() -> None:
    ds = make_synthetic_dataset("ordinal", n_items=300)
    judge = SimulatedJudge.from_dataset(ds)
    task = ds.task
    human = ds.human_labels_per_item()
    diffs = []
    for item in ds.items.values():
        label = judge.judge(item, task).label
        assert label is not None
        mean_h = np.mean([task.index(x) for x in human[item.item_id]])
        diffs.append(task.index(label) - mean_h)
    assert abs(np.mean(diffs)) < 0.1


def test_leniency_shifts_scores() -> None:
    ds = make_synthetic_dataset("ordinal", n_items=300)
    clean = SimulatedJudge.from_dataset(ds)
    lenient = SimulatedJudge.from_dataset(ds, leniency=0.5)
    task = ds.task
    shift = np.mean(
        [
            task.index(lenient.judge(i, task).label or "")
            - task.index(clean.judge(i, task).label or "")
            for i in ds.items.values()
        ]
    )
    assert 0.35 < shift < 0.55  # clipped at the top of the scale


def test_instability_changes_runs() -> None:
    ds = make_synthetic_dataset("binary", n_items=200)
    judge = SimulatedJudge.from_dataset(ds, instability=0.2)
    recs = judge_items(judge, ds.items.values(), ds.task, runs=2)
    by_item: dict[str, list[str | None]] = {}
    for r in recs:
        by_item.setdefault(r.item_id, []).append(r.label)
    changed = np.mean([v[0] != v[1] for v in by_item.values()])
    assert 0.2 < changed < 0.45  # ~ 1 - (0.8^2 + 0.2^2)


def test_unknown_item_returns_none() -> None:
    ds = make_synthetic_dataset("ordinal", n_items=5)
    judge = SimulatedJudge.from_dataset(ds)
    assert judge.judge(Item("nope", "p", "r"), ds.task).label is None


def test_pairwise_position_bias_prefers_first() -> None:
    ds = make_synthetic_dataset("pairwise", n_items=300)
    judge = SimulatedJudge.from_dataset(ds, position_bias=1.0)
    for item in list(ds.items.values())[:20]:
        assert judge.judge(item, ds.task).label == "A"


def test_categorical_and_validation() -> None:
    ds = make_synthetic_dataset("categorical", n_items=50)
    judge = SimulatedJudge.from_dataset(ds, noise=0.1)
    labels = {judge.judge(i, ds.task).label for i in ds.items.values()}
    assert labels <= set(ds.task.labels)
    import pytest

    with pytest.raises(ValueError, match="position_bias"):
        SimulatedJudge({}, ds.task, position_bias=2)
    with pytest.raises(ValueError, match="different label type"):
        judge.judge(next(iter(ds.items.values())), TaskConfig(label_type="ordinal", labels=[1, 2]))
