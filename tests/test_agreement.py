from __future__ import annotations

import math

import numpy as np
import pytest

from judgecal.agreement import analyze_agreement
from judgecal.agreement.kappa import cohen_kappa
from judgecal.config import AgreementConfig, TaskConfig
from judgecal.data import Dataset, HumanLabel, Item, JudgeRecord
from judgecal.errors import JudgeCalInputError
from judgecal.judges import SimulatedJudge, judge_items
from judgecal.stats import bootstrap_weights
from judgecal.synthetic import make_synthetic_dataset

FAST = AgreementConfig(n_bootstrap=200)


def _with_judge(ds: Dataset, **kwargs: object) -> Dataset:
    runs = int(kwargs.pop("runs", 1))  # type: ignore[call-overload]
    judge = SimulatedJudge.from_dataset(ds, **kwargs)
    ds.judge = judge_items(judge, ds.items.values(), ds.task, runs=runs)
    return ds


def test_bootstrap_resamples_items_deterministically() -> None:
    a = np.concatenate(list(bootstrap_weights(17, 30, seed=3)))
    b = np.concatenate(list(bootstrap_weights(17, 30, seed=3)))
    assert a.shape == (30, 17)
    assert (a.sum(axis=1) == 17).all()
    np.testing.assert_array_equal(a, b)


def test_metrics_match_direct_computation() -> None:
    ds = _with_judge(make_synthetic_dataset("ordinal", n_items=150), noise=0.6, seed=2)
    rep = analyze_agreement(ds, config=FAST)
    maj = ds.majority_human()
    jl = ds.judge_labels("simulated")
    items = sorted(maj)
    direct = cohen_kappa(
        [jl[i] for i in items], [maj[i] for i in items], ds.task.labels, "quadratic"
    )
    wk = rep.metrics["weighted_kappa"]
    assert wk.value == pytest.approx(direct)
    assert wk.ci_low is not None and wk.ci_high is not None
    assert wk.ci_low <= wk.value <= wk.ci_high
    acc = np.mean([jl[i] == maj[i] for i in items])
    assert rep.metrics["accuracy"].value == pytest.approx(acc)
    assert rep.headline_key == "weighted_kappa"
    assert {"spearman", "kendall", "mean_signed_error"} <= set(rep.metrics)


def test_report_is_deterministic() -> None:
    ds = _with_judge(make_synthetic_dataset("binary", n_items=80), noise=0.1)
    a = analyze_agreement(ds, config=FAST)
    b = analyze_agreement(ds, config=FAST)
    assert a.model_dump() == b.model_dump()


def test_leniency_shows_as_positive_signed_error() -> None:
    ds = _with_judge(make_synthetic_dataset("ordinal", n_items=200), leniency=0.6)
    mse = analyze_agreement(ds, config=FAST).metrics["mean_signed_error"]
    assert mse.value is not None and mse.ci_low is not None
    assert mse.ci_low > 0.3


def _manual_dataset() -> Dataset:
    task = TaskConfig(label_type="categorical", labels=["x", "y", "z"])
    rng = np.random.default_rng(0)
    human, judge, items = [], [], {}
    for i in range(60):
        iid = f"i{i}"
        items[iid] = Item(iid, "p", "r")
        truth = ["x", "y", "z"][i % 3]
        h = [truth if rng.random() < 0.8 else ["x", "y", "z"][rng.integers(3)] for _ in range(3)]
        for a, lbl in zip(("h1", "h2", "h3"), h, strict=True):
            human.append(HumanLabel(iid, a, lbl))
        judge.append(JudgeRecord(iid, "copy-h1", h[0]))  # the judge *is* annotator h1
    return Dataset(task=task, items=items, human=human, judge=judge)


def test_loao_compares_judge_and_human_on_same_pool() -> None:
    ds = _manual_dataset()
    rep = analyze_agreement(ds, config=FAST)
    assert rep.ceiling is not None
    per = {c.annotator: c for c in rep.ceiling.per_annotator}
    # For h1, the judge is identical to the held-out human, so both scores must coincide.
    assert per["h1"].judge_vs_rest == pytest.approx(per["h1"].human_vs_rest)
    # A judge that copies one annotator should look like a human: the replacement test barely
    # moves alpha (replacing h1 with itself changes nothing).
    assert rep.ceiling.alpha_drop.value is not None
    assert abs(rep.ceiling.alpha_drop.value) < 0.15
    assert rep.ceiling.loao_diff.ci_low is not None


def test_ceiling_absent_with_one_annotator() -> None:
    ds = _with_judge(make_synthetic_dataset("ordinal", n_items=60, n_annotators=1))
    rep = analyze_agreement(ds, config=FAST)
    assert rep.ceiling is None
    assert "No human ceiling" in rep.verdict.reason


def test_verdict_bands() -> None:
    good = analyze_agreement(
        _with_judge(make_synthetic_dataset("binary", n_items=200)), config=FAST
    )
    assert good.verdict.label in {"RELIABLE", "USE WITH CAUTION"}
    noisy = _with_judge(make_synthetic_dataset("binary", n_items=200), noise=0.45)
    assert analyze_agreement(noisy, config=FAST).verdict.label == "UNRELIABLE"
    strict = AgreementConfig(n_bootstrap=100, unreliable_below=0.99, reliable_at=0.995)
    assert (
        analyze_agreement(
            _with_judge(make_synthetic_dataset("binary", n_items=200)), config=strict
        ).verdict.label
        == "UNRELIABLE"
    )


def test_counts_unparseable_missing_and_ties() -> None:
    task = TaskConfig(label_type="binary", labels=["no", "yes"])
    human = [
        HumanLabel("a", "h1", "yes"), HumanLabel("a", "h2", "no"),  # tie -> "no" (first label)
        HumanLabel("b", "h1", "yes"), HumanLabel("c", "h1", "no"), HumanLabel("d", "h1", "yes"),
    ]  # fmt: skip
    judge = [JudgeRecord("a", "j", "no"), JudgeRecord("b", "j", None), JudgeRecord("c", "j", "no")]
    rep = analyze_agreement(Dataset(task=task, human=human, judge=judge), config=FAST)
    assert rep.n_majority_ties == 1
    assert rep.n_unparseable == 1
    assert rep.n_judge_missing == 1
    assert rep.n_scored == 2
    assert rep.cost.n_unparseable == 1


def test_degenerate_kappa_gives_insufficient_data() -> None:
    task = TaskConfig(label_type="binary", labels=["no", "yes"])
    human = [HumanLabel(f"i{i}", "h1", "yes") for i in range(10)]
    judge = [JudgeRecord(f"i{i}", "j", "yes") for i in range(10)]
    rep = analyze_agreement(Dataset(task=task, human=human, judge=judge), config=FAST)
    assert rep.metrics["kappa"].value is None
    assert rep.verdict.label == "INSUFFICIENT DATA"


def test_judge_id_resolution() -> None:
    ds = _with_judge(make_synthetic_dataset("binary", n_items=20))
    ds.judge += [JudgeRecord(r.item_id, "other", r.label) for r in ds.judge]
    with pytest.raises(JudgeCalInputError, match="several judges"):
        analyze_agreement(ds, config=FAST)
    with pytest.raises(JudgeCalInputError, match="not found"):
        analyze_agreement(ds, "nope", config=FAST)
    assert analyze_agreement(ds, "other", config=FAST).judge_id == "other"


def test_slices_and_runs_summary() -> None:
    ds = _with_judge(
        make_synthetic_dataset("ordinal", n_items=200), noise=0.5, instability=0.3, runs=3
    )
    rep = analyze_agreement(ds, config=FAST)
    dims = {s.dimension for s in rep.slices}
    assert {"generator", "meta.domain", "meta.difficulty", "human_label"} <= dims
    worst = rep.worst_slices()
    assert len(worst) == 3
    assert (worst[0].error.value or 0) >= (worst[-1].error.value or 0)
    assert rep.runs is not None
    assert rep.runs.max_runs == 3
    assert (rep.runs.any_disagreement.value or 0) > 0.3
    assert rep.runs.headline_majority_vote.value is not None


def test_alpha_headline_option() -> None:
    ds = _with_judge(make_synthetic_dataset("categorical", n_items=100), noise=0.1)
    rep = analyze_agreement(ds, config=AgreementConfig(n_bootstrap=100, headline="alpha"))
    assert rep.headline_key == "alpha"
    assert rep.verdict.headline_name == "Krippendorff's α"
    assert rep.ceiling is not None and rep.ceiling.metric_name == "Krippendorff's α"
    assert not math.isnan(rep.verdict.headline.value or math.nan)
