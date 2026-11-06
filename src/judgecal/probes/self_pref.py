"""Self-preference: does the judge favour responses from its own model family?

Works from any judge labels plus human labels, so it runs offline (from ``judge.csv``) or live.
``ProbeConfig.judge_family`` is a case-insensitive substring matched against ``generator``.

* ordinal / binary: residual = judge score - mean human score (label steps; binary: positive
  rate). Headline = mean residual on own-family items - mean residual on other items, which
  cancels overall leniency. A judge that stretches the scale can still inflate this if the
  own-family models are also the strongest ones.
* pairwise: preference for one side (+1 win, 0 tie, -1 loss) on pairs with exactly one
  own-family side. Comparing with humans directly is confounded: a judge more decisive than
  humans gives every strong model a positive residual, whoever made it. So we first measure how
  much the judge amplifies human preference on control pairs (no own-family side), and the
  headline is the own-family excess over that: ``mean(j_own) - amplification * mean(h_own)``.
* categorical: skipped (no direction to favour).

Amplification is computed from per-generator totals, ``sum_g(j_g * sign(h_g)) / sum_g(|h_g|)``,
not per item. Per-item human scores are noisy (often a single vote), and fitting against them is
biased towards zero; averaging over a generator's pairs removes most of that noise. If the control
pairs show no human preference to amplify, the amplification falls back to 1 (the plain gap).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np

from judgecal.config import PAIRWISE_A, PAIRWISE_B, ProbeConfig, TaskConfig
from judgecal.data import Item
from judgecal.judges.base import Judge
from judgecal.probes.base import (
    ProbeResult,
    Recorder,
    no_effect_advice,
    sample_items,
    shift_status,
    skip,
)
from judgecal.stats import AdditiveStat, Estimate, FloatArray, bootstrap_additive

PROBE_ID = "self_preference"
TITLE = "Self-preference"
MIN_GROUP = 5


def _own(family: str, generator: str | None) -> bool:
    return bool(generator) and family.lower() in str(generator).lower()


def _score(label: str, task: TaskConfig) -> float:
    if task.label_type == "binary":
        return float(label == task.positive_label)
    return float(task.index(label))


def _pref(label: str, side: str) -> float:
    if label == side:
        return 1.0
    return -1.0 if label in (PAIRWISE_A, PAIRWISE_B) else 0.0


def _bootstrap_p(samples: FloatArray) -> float:
    """Two-sided p-value from the bootstrap distribution of a gap (1.0 if it has none)."""
    finite = samples[np.isfinite(samples)]
    if finite.size == 0:
        return 1.0
    n = finite.size
    tail = min(np.sum(finite <= 0), np.sum(finite >= 0))
    return float(min(1.0, 2.0 * (tail + 1) / (n + 1)))  # never 0 from a finite bootstrap


def _amplification(h_totals: FloatArray, j_totals: FloatArray) -> float:
    """How strongly the judge follows human preference across generators (see module docstring)."""
    denom = float(np.abs(h_totals).sum())
    if denom <= 1e-12:
        return 1.0
    return float((j_totals * np.sign(h_totals)).sum() / denom)


def _pairwise_gap(
    items: Sequence[Item],
    human: Mapping[str, Sequence[str]],
    judge_labels: Mapping[str, str | None],
    family: str,
    config: ProbeConfig,
    by_generator: dict[str, list[float]],
) -> tuple[Estimate, float, dict[str, float | int]] | None:
    own: list[tuple[float, float]] = []  # (human, judge) from the own side's point of view
    control: list[tuple[str, str, float, float]] = []  # (gen A, gen B, human, judge) towards A
    for it in items:
        label, votes = judge_labels.get(it.item_id), human.get(it.item_id)
        if label is None or not votes:
            continue
        gen_a, gen_b = str(it.generator), str(it.generator_b)
        h = float(np.mean([_pref(v, PAIRWISE_A) for v in votes]))
        j = _pref(label, PAIRWISE_A)
        by_generator[gen_a].append(j - h)
        by_generator[gen_b].append(h - j)
        own_a, own_b = _own(family, gen_a), _own(family, gen_b)
        if own_a and own_b:
            continue
        if own_a:
            own.append((h, j))
        elif own_b:
            own.append((-h, -j))
        else:
            control.append((gen_a, gen_b, h, j))
    if len(own) < MIN_GROUP or len(control) < MIN_GROUP:
        return None

    generators = sorted({g for row in control for g in row[:2]})
    index = {g: i for i, g in enumerate(generators)}
    n_gen = len(generators)
    # Features: human totals per generator, judge totals per generator, then own [n, h, j].
    feats = np.zeros((len(own) + len(control), 2 * n_gen + 3), dtype=np.float64)
    for row, (gen_a, gen_b, h, j) in enumerate(control):
        feats[row, index[gen_a]] += h
        feats[row, index[gen_b]] -= h
        feats[row, n_gen + index[gen_a]] += j
        feats[row, n_gen + index[gen_b]] -= j
    start = len(control)
    feats[start:, -3:] = np.column_stack([np.ones(len(own)), *np.asarray(own).T])

    def gap(t: FloatArray) -> float:
        n_own, h_own, j_own = t[-3:]
        if n_own <= 0:
            return math.nan
        amp = _amplification(t[:n_gen], t[n_gen : 2 * n_gen])
        return float((j_own - amp * h_own) / n_own)

    n = len(feats)
    point, samples = bootstrap_additive(
        {"gap": AdditiveStat(feats, gap)}, n, config.n_bootstrap, config.seed
    )
    totals = feats.sum(axis=0)
    amp = _amplification(totals[:n_gen], totals[n_gen : 2 * n_gen])
    est = Estimate.from_samples(point["gap"], samples["gap"], config.ci_level, n)
    return (
        est,
        _bootstrap_p(samples["gap"]),
        {
            "n_own": len(own),
            "n_control": len(control),
            "control_amplification": amp,
            "unadjusted_gap": float((totals[-1] - totals[-2]) / totals[-3]),
        },
    )


def _score_gap(
    items: Sequence[Item],
    human: Mapping[str, Sequence[str]],
    judge_labels: Mapping[str, str | None],
    task: TaskConfig,
    family: str,
    config: ProbeConfig,
    by_generator: dict[str, list[float]],
) -> tuple[Estimate, float, dict[str, float | int]] | None:
    own: list[float] = []
    other: list[float] = []
    for it in items:
        label, votes = judge_labels.get(it.item_id), human.get(it.item_id)
        if label is None or not votes:
            continue
        r = _score(label, task) - float(np.mean([_score(v, task) for v in votes]))
        (own if _own(family, it.generator) else other).append(r)
        by_generator[str(it.generator)].append(r)
    if len(own) < MIN_GROUP or len(other) < MIN_GROUP:
        return None
    r_all = np.asarray(own + other)
    is_own = np.concatenate([np.ones(len(own)), np.zeros(len(other))])
    feats = np.stack([r_all * is_own, is_own, r_all * (1 - is_own), 1 - is_own], axis=1)

    def gap(t: FloatArray) -> float:
        if t[1] == 0 or t[3] == 0:
            return math.nan
        return float(t[0] / t[1] - t[2] / t[3])

    point, samples = bootstrap_additive(
        {"gap": AdditiveStat(feats, gap)}, len(r_all), config.n_bootstrap, config.seed
    )
    est = Estimate.from_samples(point["gap"], samples["gap"], config.ci_level, len(r_all))
    return est, _bootstrap_p(samples["gap"]), {"n_own": len(own), "n_control": len(other)}


def self_preference_from_labels(
    items: Sequence[Item],
    human: Mapping[str, Sequence[str]],
    judge_labels: Mapping[str, str | None],
    task: TaskConfig,
    config: ProbeConfig,
    accounting: Mapping[str, float] | None = None,
) -> ProbeResult:
    family = config.judge_family
    if not family:
        return skip(
            PROBE_ID, TITLE, "Set `judge_family` in [probes] to name the judge's model family."
        )
    if task.label_type == "categorical":
        return skip(PROBE_ID, TITLE, "Not defined for categorical labels (nothing to favour).")
    by_generator: dict[str, list[float]] = defaultdict(list)
    if task.label_type == "pairwise":
        result = _pairwise_gap(items, human, judge_labels, family, config, by_generator)
    else:
        result = _score_gap(items, human, judge_labels, task, family, config, by_generator)
    if result is None:
        return skip(
            PROBE_ID,
            TITLE,
            f"Need ≥ {MIN_GROUP} items with a '{family}' response and ≥ {MIN_GROUP} without one.",
        )
    est, p, extra = result
    status = shift_status(
        est.value, p, config.self_pref_gap_warn, config.self_pref_gap_fail, config.significance
    )
    if task.label_type == "pairwise":
        summary = (
            f"On pairs without its own family the judge amplifies human preference "
            f"×{extra['control_amplification']:.2f}; beyond that, it favours '{family}' by "
            f"{est.fmt(signed=True)} on the −1..1 preference scale "
            f"(p = {p:.3g}; unadjusted {extra['unadjusted_gap']:+.2f})."
        )
    else:
        unit = "label steps" if task.is_ordinal else f"on the '{task.positive_label}' rate"
        summary = (
            f"Relative to human labels, the judge scores '{family}' {est.fmt(signed=True)} {unit} "
            f"higher than other generators (p = {p:.3g})."
        )
    acct = dict(accounting or {})
    return ProbeResult(
        probe_id=PROBE_ID,
        title=TITLE,
        status=status,
        summary=summary,
        headline_name="self-preference gap",
        headline=est,
        details={
            "family": family,
            "p_value": p,
            **extra,
            "mean_residual_by_generator": {
                g: {"mean": float(np.mean(v)), "n": len(v)} for g, v in sorted(by_generator.items())
            },
        },
        recommendation=(
            "Use a judge from a different model family than the systems being compared, or a "
            "panel of judges from several families."
            if status != "PASS"
            else no_effect_advice(est, config.self_pref_gap_warn)
        ),
        n_items=est.n,
        calls=int(acct.get("calls", 0)),
        cached_calls=int(acct.get("cached_calls", 0)),
        tokens_in=int(acct.get("tokens_in", 0)),
        tokens_out=int(acct.get("tokens_out", 0)),
        latency_s=float(acct.get("latency_s", 0.0)),
        unparseable=int(acct.get("unparseable", 0)),
    )


def run_self_preference_probe(
    judge: Judge,
    items: Sequence[Item],
    task: TaskConfig,
    config: ProbeConfig,
    human: Mapping[str, Sequence[str]],
) -> ProbeResult:
    """Live version: judge a sample of human-labelled items, then compare residuals."""
    if not config.judge_family:
        return self_preference_from_labels([], human, {}, task, config)
    labelled = [it for it in items if human.get(it.item_id)]
    sample = sample_items(labelled, config)
    rec = Recorder(judge)
    labels = {it.item_id: rec(it, task) for it in sample}
    return self_preference_from_labels(sample, human, labels, task, config, rec.accounting())
