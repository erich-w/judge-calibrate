"""Offline agreement analysis: judge vs humans, against the human ceiling, with bootstrap CIs."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from judgecal.agreement.ceiling import plan_ceiling
from judgecal.agreement.confusion import Confusion, confusion
from judgecal.agreement.correlation import kendall_tau, spearman
from judgecal.agreement.encode import Encoded, encode, pair_stat, ratio_stat
from judgecal.config import AgreementConfig, ProbeConfig, TaskConfig
from judgecal.data import Dataset, JudgeRecord
from judgecal.errors import JudgeCalInputError
from judgecal.majority import TIE_BREAK_RULE
from judgecal.probes.base import ProbeResult
from judgecal.stats import (
    AdditiveStat,
    Estimate,
    FloatArray,
    IntArray,
    bootstrap_additive,
    bootstrap_generic,
    bootstrap_mean,
)

VerdictLabel = Literal["RELIABLE", "USE WITH CAUTION", "UNRELIABLE", "INSUFFICIENT DATA"]

METRIC_LABELS = {
    "accuracy": "Exact agreement vs majority human",
    "kappa": "Cohen's κ vs majority human",
    "weighted_kappa": "Quadratic-weighted κ vs majority human",
    "alpha": "Krippendorff's α (judge, majority human)",
    "spearman": "Spearman ρ vs mean human score",
    "kendall": "Kendall τ-b vs mean human score",
    "mean_signed_error": "Mean signed error (judge − mean human)",
    "mean_abs_error": "Mean absolute error vs mean human",
}


class Verdict(BaseModel):
    model_config = ConfigDict(frozen=True)

    label: VerdictLabel
    headline_name: str
    headline: Estimate
    reason: str
    recommendation: str


class AnnotatorComparison(BaseModel):
    model_config = ConfigDict(frozen=True)

    annotator: str
    n_items: int
    human_vs_rest: float | None
    judge_vs_rest: float | None


class Ceiling(BaseModel):
    """Human-human agreement and how the judge compares (see :mod:`judgecal.agreement.ceiling`)."""

    model_config = ConfigDict(frozen=True)

    metric_name: str
    n_annotators: int
    human_pairwise: Estimate
    n_pairs: int
    loao_human: Estimate
    loao_judge: Estimate
    loao_diff: Estimate
    per_annotator: tuple[AnnotatorComparison, ...]
    alpha_humans: Estimate
    alpha_replaced: Estimate
    alpha_drop: Estimate


class SliceResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    dimension: str
    value: str
    n: int
    error: Estimate
    accuracy: float | None
    agreement: float | None


class CostSummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    n_calls: int
    n_unparseable: int
    tokens_in: int | None
    tokens_out: int | None
    latency_mean_s: float | None
    latency_p50_s: float | None
    latency_p95_s: float | None


class RunsSummary(BaseModel):
    """Offline view of repeated judge runs (``run`` column) -- stability and majority vote."""

    model_config = ConfigDict(frozen=True)

    max_runs: int
    n_items_multi_run: int
    any_disagreement: Estimate
    headline_first_run: Estimate
    headline_majority_vote: Estimate


class AgreementReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    task: TaskConfig
    config: AgreementConfig
    judge_id: str
    n_items: int
    n_scored: int
    n_judge_missing: int
    n_unparseable: int
    n_annotators: int
    labels_per_item: float
    n_majority_ties: int
    tie_rule: str
    headline_key: str
    metrics: dict[str, Estimate]
    confusion: Confusion
    ceiling: Ceiling | None
    verdict: Verdict
    slice_error_metric: str
    slices: tuple[SliceResult, ...]
    cost: CostSummary
    runs: RunsSummary | None
    offline_probes: tuple[ProbeResult, ...] = ()

    def worst_slices(self, n: int | None = None) -> list[SliceResult]:
        n = self.config.top_slices if n is None else n
        ranked = [s for s in self.slices if s.error.value is not None]
        ranked.sort(key=lambda s: (-(s.error.value or 0.0), s.dimension, s.value))
        return ranked[:n]


def _nan_to_none(x: float | None) -> float | None:
    if x is None or not math.isfinite(x):
        return None
    return float(x)


def _headline_key(task: TaskConfig, cfg: AgreementConfig) -> str:
    if cfg.headline == "alpha":
        return "alpha"
    return "weighted_kappa" if task.is_ordinal else "kappa"


def _core_stats(enc: Encoded) -> dict[str, AdditiveStat]:
    task = enc.task
    j, maj = enc.judge, enc.majority
    valid = (j >= 0) & (maj >= 0)
    stats: dict[str, AdditiveStat] = {
        "accuracy": ratio_stat((j == maj).astype(np.float64), valid),
        ("weighted_kappa" if task.is_ordinal else "kappa"): pair_stat(j, maj, task, "kappa"),
        "alpha": pair_stat(j, maj, task, "alpha"),
    }
    if task.is_ordinal:
        jv = np.where(j >= 0, enc.values[np.clip(j, 0, None)], np.nan)
        diff = jv - enc.mean_human
        ok = np.isfinite(diff)
        stats["mean_signed_error"] = ratio_stat(np.nan_to_num(diff), ok)
        stats["mean_abs_error"] = ratio_stat(np.abs(np.nan_to_num(diff)), ok)
    return stats


def _correlations(enc: Encoded, cfg: AgreementConfig) -> dict[str, Estimate]:
    jv = np.where(enc.judge >= 0, enc.values[np.clip(enc.judge, 0, None)], np.nan)
    hv = enc.mean_human
    ok = np.isfinite(jv) & np.isfinite(hv)
    x, y = jv[ok], hv[ok]
    out = {}
    for name, fn in (("spearman", spearman), ("kendall", kendall_tau)):

        def resampled(idx: IntArray, f: Callable[[FloatArray, FloatArray], float] = fn) -> float:
            return f(x[idx], y[idx])

        point = fn(x, y)
        samples = bootstrap_generic(resampled, x.size, cfg.n_bootstrap, cfg.seed)
        out[name] = Estimate.from_samples(point, samples, cfg.ci_level, int(x.size))
    return out


def _slices(enc: Encoded, dataset: Dataset, cfg: AgreementConfig) -> list[SliceResult]:
    task = enc.task
    groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    meta_values: dict[str, set[str]] = defaultdict(set)
    for i, item_id in enumerate(enc.item_ids):
        item = dataset.items.get(item_id)
        if item is None:
            continue
        if item.generator is not None:
            groups[("generator", item.generator)].append(i)
        for key, value in (item.meta or {}).items():
            if isinstance(value, (str, int, float, bool)):
                groups[(f"meta.{key}", str(value))].append(i)
                meta_values[key].add(str(value))
        if enc.majority[i] >= 0:
            groups[("human_label", task.labels[enc.majority[i]])].append(i)
    skip_meta = {
        f"meta.{k}" for k, v in meta_values.items() if len(v) > cfg.max_slice_values or len(v) < 2
    }
    generators = {v for (d, v) in groups if d == "generator"}
    if len(generators) < 2:
        skip_meta.add("generator")

    j, maj = enc.judge, enc.majority
    valid = (j >= 0) & (maj >= 0)
    if task.is_ordinal:
        jv = np.where(j >= 0, enc.values[np.clip(j, 0, None)], np.nan)
        err_all = np.abs(jv - enc.mean_human)
    else:
        err_all = np.where(valid, (j != maj).astype(np.float64), np.nan)

    out: list[SliceResult] = []
    for (dim, value), idx_list in sorted(groups.items()):
        if dim in skip_meta:
            continue
        idx = np.asarray(idx_list, dtype=np.int64)
        idx = idx[valid[idx]]
        if idx.size < cfg.min_slice_size:
            continue
        err = err_all[idx]
        stats = {
            "error": ratio_stat(np.nan_to_num(err), np.isfinite(err)),
            "acc": ratio_stat((j[idx] == maj[idx]).astype(np.float64), np.ones(idx.size, bool)),
        }
        if dim != "human_label":
            stats["agree"] = pair_stat(j[idx], maj[idx], task, "kappa")
        point, samples = bootstrap_additive(stats, idx.size, cfg.n_bootstrap, cfg.seed)
        out.append(
            SliceResult(
                dimension=dim,
                value=value,
                n=int(idx.size),
                error=Estimate.from_samples(
                    point["error"], samples["error"], cfg.ci_level, int(idx.size)
                ),
                accuracy=_nan_to_none(point["acc"]),
                agreement=_nan_to_none(point.get("agree")),
            )
        )
    return out


def _cost(records: list[JudgeRecord]) -> CostSummary:
    lat = np.asarray([r.latency_s for r in records if r.latency_s is not None], dtype=np.float64)
    tin = [r.tokens_in for r in records if r.tokens_in is not None]
    tout = [r.tokens_out for r in records if r.tokens_out is not None]
    return CostSummary(
        n_calls=len(records),
        n_unparseable=sum(r.label is None for r in records),
        tokens_in=sum(tin) if tin else None,
        tokens_out=sum(tout) if tout else None,
        latency_mean_s=float(lat.mean()) if lat.size else None,
        latency_p50_s=float(np.quantile(lat, 0.5)) if lat.size else None,
        latency_p95_s=float(np.quantile(lat, 0.95)) if lat.size else None,
    )


def _runs_summary(dataset: Dataset, judge_id: str, cfg: AgreementConfig) -> RunsSummary | None:
    runs = dataset.judge_runs(judge_id)
    max_runs = max((len(v) for v in runs.values()), default=0)
    if max_runs < 2:
        return None
    multi = {k: [x for x in v.values() if x is not None] for k, v in runs.items()}
    multi = {k: v for k, v in multi.items() if len(v) >= 2}
    disagree = np.asarray([float(len(set(v)) > 1) for v in multi.values()])
    any_dis = bootstrap_mean(disagree, cfg.n_bootstrap, cfg.seed, cfg.ci_level)
    key = _headline_key(dataset.task, cfg)
    metric: Literal["kappa", "alpha"] = "alpha" if key == "alpha" else "kappa"
    heads = {}
    aggs: tuple[Literal["first", "majority"], ...] = ("first", "majority")
    for agg in aggs:
        enc = encode(dataset, dataset.judge_labels(judge_id, agg))
        stat = pair_stat(enc.judge, enc.majority, dataset.task, metric)
        point, samples = bootstrap_additive({"h": stat}, enc.n, cfg.n_bootstrap, cfg.seed)
        n_valid = int(((enc.judge >= 0) & (enc.majority >= 0)).sum())
        heads[agg] = Estimate.from_samples(point["h"], samples["h"], cfg.ci_level, n_valid)
    return RunsSummary(
        max_runs=max_runs,
        n_items_multi_run=len(multi),
        any_disagreement=any_dis,
        headline_first_run=heads["first"],
        headline_majority_vote=heads["majority"],
    )


def _within_ceiling(ceiling: Ceiling) -> bool:
    """The judge's leave-one-out agreement is at least the lower CI bound of the human ceiling."""
    judge, human = ceiling.loao_judge.value, ceiling.loao_human
    if judge is None or human.value is None:
        return False
    return judge >= (human.value if human.ci_low is None else human.ci_low)


def _verdict(
    headline_name: str, headline: Estimate, ceiling: Ceiling | None, cfg: AgreementConfig
) -> Verdict:
    h = headline.value
    bands = f"bands: < {cfg.unreliable_below} unreliable, ≥ {cfg.reliable_at} reliable"
    if h is None:
        return Verdict(
            label="INSUFFICIENT DATA",
            headline_name=headline_name,
            headline=headline,
            reason="The agreement statistic is undefined (too few scored items or a constant rater).",
            recommendation="Label more items, with more than one class represented, and re-run.",
        )
    if h < cfg.unreliable_below:
        return Verdict(
            label="UNRELIABLE",
            headline_name=headline_name,
            headline=headline,
            reason=f"{headline_name} = {headline.fmt()} is below {cfg.unreliable_below} ({bands}).",
            recommendation="Do not use this judge as-is: revise the rubric/prompt or use a "
            "stronger model, then re-check against the human labels.",
        )
    if h < cfg.reliable_at:
        reason = (
            f"{headline_name} = {headline.fmt()} is between {cfg.unreliable_below} and "
            f"{cfg.reliable_at} ({bands})."
        )
        recommendation = (
            "Use for coarse comparisons only; report its agreement with humans alongside any "
            "result and look at the worst slices below."
        )
        if ceiling is not None and _within_ceiling(ceiling):
            reason += (
                f" Humans agree no better with each other ({ceiling.loao_human.fmt()}), so the "
                "limit may be the task or its labels rather than the judge."
            )
            recommendation = (
                "The judge is about as good as another annotator on this task, but neither is "
                "precise: compare aggregates rather than single verdicts, and tighten the rubric "
                "if you need more."
            )
        return Verdict(
            label="USE WITH CAUTION",
            headline_name=headline_name,
            headline=headline,
            reason=reason,
            recommendation=recommendation,
        )
    if ceiling is not None and ceiling.loao_human.value is not None:
        jl = ceiling.loao_judge.value
        if not _within_ceiling(ceiling):
            return Verdict(
                label="USE WITH CAUTION",
                headline_name=headline_name,
                headline=headline,
                reason=f"{headline_name} = {headline.fmt()} clears {cfg.reliable_at}, but the "
                f"judge's leave-one-out agreement ({jl:.2f}) is below the human-ceiling CI "
                f"({ceiling.loao_human.fmt()}).",
                recommendation="The judge agrees less with the human pool than a human does; "
                "check the slices and probes before relying on it.",
            )
        return Verdict(
            label="RELIABLE",
            headline_name=headline_name,
            headline=headline,
            reason=f"{headline_name} = {headline.fmt()} clears {cfg.reliable_at} and the judge's "
            f"leave-one-out agreement ({jl if jl is not None else float('nan'):.2f}) is within "
            f"or above the human ceiling ({ceiling.loao_human.fmt()}).",
            recommendation="Fine to use for this task; keep re-checking on fresh labels when the "
            "prompt, model or data distribution changes.",
        )
    return Verdict(
        label="RELIABLE",
        headline_name=headline_name,
        headline=headline,
        reason=f"{headline_name} = {headline.fmt()} clears {cfg.reliable_at}. No human ceiling "
        "(needs ≥ 2 annotators), so this is judged against the band only.",
        recommendation="Fine to use for this task; add a second annotator on a subset to "
        "measure the human ceiling.",
    )


def headline_display_name(key: str) -> str:
    return {
        "kappa": "Cohen's κ",
        "weighted_kappa": "Quadratic-weighted κ",
        "alpha": "Krippendorff's α",
    }[key]


def resolve_judge_id(dataset: Dataset, judge_id: str | None) -> str:
    ids = dataset.judge_ids
    if not ids:
        raise JudgeCalInputError("no judge outputs loaded")
    if judge_id is None:
        if len(ids) > 1:
            raise JudgeCalInputError(f"several judges found {ids}; pick one with judge_id")
        return ids[0]
    if judge_id not in ids:
        raise JudgeCalInputError(f"judge_id {judge_id!r} not found; available: {ids}")
    return judge_id


def analyze_agreement(
    dataset: Dataset,
    judge_id: str | None = None,
    config: AgreementConfig | None = None,
    probe_config: ProbeConfig | None = None,
) -> AgreementReport:
    """Compare a judge with the human labels: metrics, human ceiling, verdict, slices, cost.

    If ``probe_config.judge_family`` is set, the self-preference probe is also computed offline
    from the judge's labels.
    """
    cfg = config or AgreementConfig()
    task = dataset.task
    jid = resolve_judge_id(dataset, judge_id)
    judge_labels = dataset.judge_labels(jid, cfg.judge_aggregation)
    enc = encode(dataset, judge_labels)
    if enc.n == 0:
        raise JudgeCalInputError("no items with human labels")
    key = _headline_key(task, cfg)
    pair_metric: Literal["kappa", "alpha"] = "alpha" if key == "alpha" else "kappa"

    stats = _core_stats(enc)
    plan = plan_ceiling(enc, pair_metric, cfg.min_overlap)
    all_stats = dict(stats)
    derived = {}
    if plan is not None:
        all_stats.update(plan.stats)
        derived.update(plan.derived)
    point, samples = bootstrap_additive(all_stats, enc.n, cfg.n_bootstrap, cfg.seed, derived)

    valid = (enc.judge >= 0) & (enc.majority >= 0)
    n_scored = int(valid.sum())

    def est(name: str, n: int = n_scored) -> Estimate:
        if name not in point:
            return Estimate(value=None, n=0)
        return Estimate.from_samples(point[name], samples[name], cfg.ci_level, n)

    metrics = {name: est(name) for name in stats}
    if task.is_ordinal:
        metrics.update(_correlations(enc, cfg))

    ceiling = None
    if plan is not None:
        metric_name = headline_display_name(key)
        n_loao = sum(n for _, n in plan.loao_annotators)
        human_pairwise = (
            est("human_pairwise", sum(n for *_, n in plan.pairs))
            if plan.pairs_have_ci
            else Estimate(value=_nan_to_none(plan.pair_point), n=sum(n for *_, n in plan.pairs))
        )
        ceiling = Ceiling(
            metric_name=metric_name,
            n_annotators=len(enc.annotators),
            human_pairwise=human_pairwise,
            n_pairs=len(plan.pairs),
            loao_human=est("ceiling", n_loao),
            loao_judge=est("judge_loao", n_loao),
            loao_diff=est("loao_diff", n_loao),
            per_annotator=tuple(
                AnnotatorComparison(
                    annotator=ann,
                    n_items=n,
                    human_vs_rest=_nan_to_none(point[f"loao_h:{ann}"]),
                    judge_vs_rest=_nan_to_none(point[f"loao_j:{ann}"]),
                )
                for ann, n in plan.loao_annotators
            ),
            alpha_humans=est("alpha_humans", enc.n),
            alpha_replaced=est("alpha_replaced", enc.n),
            alpha_drop=est("alpha_drop", enc.n),
        )

    headline = metrics[key]
    verdict = _verdict(headline_display_name(key), headline, ceiling, cfg)
    records = dataset.judge_records(jid)
    offline: tuple[ProbeResult, ...] = ()
    if probe_config is not None and probe_config.judge_family:
        from judgecal.probes.self_pref import self_preference_from_labels

        sp = self_preference_from_labels(
            list(dataset.items.values()),
            dataset.human_labels_per_item(),
            judge_labels,
            task,
            probe_config,
        )
        offline = (sp.model_copy(update={"title": "Self-preference (offline)"}),)
    labelled_items = set(enc.item_ids)
    return AgreementReport(
        task=task,
        config=cfg,
        judge_id=jid,
        n_items=enc.n,
        n_scored=n_scored,
        n_judge_missing=int(sum(i not in judge_labels for i in labelled_items)),
        n_unparseable=int(enc.judge_unparseable.sum()),
        n_annotators=len(enc.annotators),
        labels_per_item=float(enc.counts.sum() / enc.n),
        n_majority_ties=int(enc.ties.sum()),
        tie_rule=TIE_BREAK_RULE,
        headline_key=key,
        metrics=metrics,
        confusion=confusion(
            np.where(valid, enc.majority, -1), np.where(valid, enc.judge, -1), task.labels
        ),
        ceiling=ceiling,
        verdict=verdict,
        slice_error_metric=(
            "mean absolute error vs mean human score (label points)"
            if task.is_ordinal
            else "error rate (1 − exact agreement with majority human)"
        ),
        slices=tuple(_slices(enc, dataset, cfg)),
        cost=_cost(records),
        runs=_runs_summary(dataset, jid, cfg),
        offline_probes=offline,
    )
