"""Mitigation helpers and before/after comparisons.

* :class:`SwapAggregatedJudge` judges a pair in both orders and only keeps a verdict both orders
  agree on. Disagreement becomes ``tie`` (as in Zheng et al. 2023), or, for tasks without a tie
  label, the original-order verdict.
* :class:`MajorityVoteJudge` samples the base judge ``n`` times and takes the majority label,
  using the documented tie-break.

Both are ordinary :class:`~judgecal.judges.base.Judge` objects, so probes and agreement analysis
work on them unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence

from judgecal.agreement.report import analyze_agreement
from judgecal.card.model import MitigationResult
from judgecal.config import PAIRWISE_TIE, AgreementConfig, ProbeConfig, TaskConfig
from judgecal.data import Dataset, HumanLabel, Item, JudgeOutput, JudgeRecord, Usage
from judgecal.judges.base import Judge
from judgecal.majority import majority_label
from judgecal.probes.base import sample_items, swap_pairwise, swapped_item
from judgecal.probes.position import run_position_probe
from judgecal.probes.stability import run_stability_probe
from judgecal.stats import Estimate


class SwapAggregatedJudge:
    """Pairwise judge that is order-symmetric by construction (two calls per item)."""

    def __init__(self, judge: Judge) -> None:
        self.base = judge

    @property
    def judge_id(self) -> str:
        return f"{self.base.judge_id}+swap"

    def judge(self, item: Item, task: TaskConfig, *, run: int = 0) -> JudgeOutput:
        if task.label_type != "pairwise":
            return self.base.judge(item, task, run=run)
        first = self.base.judge(item, task, run=run)
        second = self.base.judge(swapped_item(item), task, run=run)
        usage = first.usage + second.usage
        a, b = first.label, swap_pairwise(second.label)
        raw = f"original: {first.raw_output}\nswapped: {second.raw_output}"
        if a is None or b is None:
            return JudgeOutput(label=a if a is not None else b, raw_output=raw, usage=usage)
        if a == b:
            return JudgeOutput(label=a, raw_output=raw, usage=usage)
        return JudgeOutput(label=PAIRWISE_TIE if task.has_tie else a, raw_output=raw, usage=usage)


class MajorityVoteJudge:
    """Majority label over ``n`` samples of the base judge (runs ``run*n .. run*n + n - 1``)."""

    def __init__(self, judge: Judge, n: int = 5) -> None:
        if n < 1:
            raise ValueError("n must be >= 1")
        self.base = judge
        self.n = n

    @property
    def judge_id(self) -> str:
        return f"{self.base.judge_id}+vote{self.n}"

    def judge(self, item: Item, task: TaskConfig, *, run: int = 0) -> JudgeOutput:
        usage = Usage()
        labels: list[str] = []
        raws = []
        for r in range(run * self.n, run * self.n + self.n):
            out = self.base.judge(item, task, run=r)
            usage = usage + out.usage
            raws.append(out.raw_output)
            if out.label is not None:
                labels.append(out.label)
        label = majority_label(labels, task)[0] if labels else None
        return JudgeOutput(label=label, raw_output="\n---\n".join(raws), usage=usage)


def _agreement_on(
    items: Sequence[Item],
    human: Sequence[HumanLabel],
    judge: Judge,
    task: TaskConfig,
    config: AgreementConfig,
) -> Estimate:
    ids = {it.item_id for it in items}
    ds = Dataset(
        task=task,
        items={it.item_id: it for it in items},
        human=[h for h in human if h.item_id in ids],
        judge=[
            JudgeRecord(it.item_id, judge.judge_id, judge.judge(it, task).label) for it in items
        ],
    )
    report = analyze_agreement(ds, judge.judge_id, config)
    return report.metrics[report.headline_key]


def compare_mitigations(
    judge: Judge,
    items: Sequence[Item],
    task: TaskConfig,
    human: Sequence[HumanLabel],
    *,
    which: Sequence[str] = ("swap", "majority"),
    agreement_config: AgreementConfig | None = None,
    probe_config: ProbeConfig | None = None,
    votes: int = 5,
    measure_bias: bool = True,
) -> tuple[MitigationResult, ...]:
    """Before/after on a sample of human-labelled items: agreement, plus (if ``measure_bias``)
    the bias each mitigation targets (flip rate for swapping, run disagreement for voting).

    Each judge labels every sampled item once (run 0) for the agreement comparison.
    """
    a_cfg = agreement_config or AgreementConfig()
    p_cfg = probe_config or ProbeConfig()
    has_label = {h.item_id for h in human}
    labelled = [it for it in items if it.item_id in has_label]
    sample = sample_items(labelled, p_cfg)
    before = _agreement_on(sample, human, judge, task, a_cfg)
    metric = "κ" if a_cfg.headline == "kappa" else "α"
    out: list[MitigationResult] = []
    if "swap" in which and task.label_type == "pairwise":
        swap = SwapAggregatedJudge(judge)
        out.append(
            MitigationResult(
                name="Order swap + aggregate",
                description="Judge both orders; disagreement -> tie.",
                metric=f"agreement with humans ({metric})",
                before=before,
                after=_agreement_on(sample, human, swap, task, a_cfg),
                extra_calls_per_item=1,
            )
        )
        if measure_bias:
            b = run_position_probe(judge, sample, task, p_cfg).headline
            a = run_position_probe(swap, sample, task, p_cfg).headline
            if a is not None and b is not None:
                out.append(
                    MitigationResult(
                        name="Order swap + aggregate",
                        description="Judge both orders; disagreement -> tie.",
                        metric="position flip rate",
                        before=b,
                        after=a,
                        extra_calls_per_item=1,
                        notes="0 by construction: the aggregated verdict ignores order.",
                    )
                )
    if "majority" in which:
        vote = MajorityVoteJudge(judge, votes)
        out.append(
            MitigationResult(
                name=f"Majority vote ({votes} samples)",
                description="Sample the judge several times and take the majority label.",
                metric=f"agreement with humans ({metric})",
                before=before,
                after=_agreement_on(sample, human, vote, task, a_cfg),
                extra_calls_per_item=votes - 1,
            )
        )
        if measure_bias:
            small = p_cfg.model_copy(update={"stability_runs": 3})
            b = run_stability_probe(judge, sample, task, small).headline
            a = run_stability_probe(vote, sample, task, small).headline
            if a is not None and b is not None:
                out.append(
                    MitigationResult(
                        name=f"Majority vote ({votes} samples)",
                        description="Sample the judge several times and take the majority label.",
                        metric="items whose runs disagree (3 runs)",
                        before=b,
                        after=a,
                        extra_calls_per_item=votes - 1,
                    )
                )
    return tuple(out)


def demo_mitigations(
    dataset: Dataset, judge: Judge, agreement_config: AgreementConfig, probe_config: ProbeConfig
) -> tuple[MitigationResult, ...]:
    return compare_mitigations(
        judge,
        list(dataset.items.values()),
        dataset.task,
        dataset.human,
        agreement_config=agreement_config,
        probe_config=probe_config,
    )
