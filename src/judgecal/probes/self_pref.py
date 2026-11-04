"""Self-preference: does the judge favour responses from its own model family?

Works from any judge labels plus human labels, so it runs offline (from ``judge.csv``) or live.
``ProbeConfig.judge_family`` is a case-insensitive substring matched against ``generator``.

* ordinal / binary: residual = judge score - mean human score (label steps; binary: positive
  rate). Headline = mean residual on own-family items - mean residual on other items.
* pairwise: on pairs where exactly one side is own-family, preference for the own side
  (+1 win, 0 tie, -1 loss); residual = judge preference - mean human preference. Headline =
  mean residual.
* categorical: skipped (no direction to favour).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np

from judgecal.config import PAIRWISE_A, PAIRWISE_B, ProbeConfig, TaskConfig
from judgecal.data import Item
from judgecal.judges.base import Judge
from judgecal.probes.base import ProbeResult, Recorder, sample_items, shift_status, skip
from judgecal.stats import (
    AdditiveStat,
    Estimate,
    FloatArray,
    bootstrap_additive,
    bootstrap_mean,
    wilcoxon_signed_rank,
)

PROBE_ID = "self_preference"
TITLE = "Self-preference"
MIN_GROUP = 5


def _own(family: str, generator: str | None) -> bool:
    return bool(generator) and family.lower() in str(generator).lower()


def _score(label: str, task: TaskConfig) -> float:
    if task.label_type == "binary":
        return float(label == task.positive_label)
    return float(task.index(label))


def _pref(label: str, own_side: str) -> float:
    if label == own_side:
        return 1.0
    return -1.0 if label in (PAIRWISE_A, PAIRWISE_B) else 0.0


def _welch_p(a: FloatArray, b: FloatArray) -> float:
    from scipy.stats import ttest_ind

    if a.size < 2 or b.size < 2 or (np.ptp(a) == 0 and np.ptp(b) == 0):
        return 1.0 if np.mean(a) == np.mean(b) else 0.0
    p = float(ttest_ind(a, b, equal_var=False).pvalue)
    return p if np.isfinite(p) else 1.0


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
    acct = dict(accounting or {})
    by_generator: dict[str, list[float]] = defaultdict(list)
    if task.label_type == "pairwise":
        residuals = []
        for it in items:
            lbl, votes = judge_labels.get(it.item_id), human.get(it.item_id)
            own_a, own_b = _own(family, it.generator), _own(family, it.generator_b)
            if lbl is None or not votes or own_a == own_b:
                continue
            side = PAIRWISE_A if own_a else PAIRWISE_B
            r = _pref(lbl, side) - float(np.mean([_pref(v, side) for v in votes]))
            residuals.append(r)
            by_generator[str(it.generator if own_a else it.generator_b)].append(r)
        if len(residuals) < MIN_GROUP:
            return skip(
                PROBE_ID,
                TITLE,
                f"Fewer than {MIN_GROUP} pairs with exactly one '{family}' response.",
            )
        res = np.asarray(residuals)
        est = bootstrap_mean(res, config.n_bootstrap, config.seed, config.ci_level)
        p = wilcoxon_signed_rank(res)
        n_own, n_other = len(residuals), 0
        what = f"prefers its own family's response by {est.fmt(signed=True)} more than humans do (−1..1 preference scale)"
    else:
        own_r: list[float] = []
        other_r: list[float] = []
        for it in items:
            lbl, votes = judge_labels.get(it.item_id), human.get(it.item_id)
            if lbl is None or not votes:
                continue
            r = _score(lbl, task) - float(np.mean([_score(v, task) for v in votes]))
            (own_r if _own(family, it.generator) else other_r).append(r)
            by_generator[str(it.generator)].append(r)
        if len(own_r) < MIN_GROUP or len(other_r) < MIN_GROUP:
            return skip(
                PROBE_ID,
                TITLE,
                f"Need ≥ {MIN_GROUP} items from '{family}' generators and from others.",
            )
        a, b = np.asarray(own_r), np.asarray(other_r)
        n = a.size + b.size
        is_own = np.concatenate([np.ones(a.size), np.zeros(b.size)])
        r_all = np.concatenate([a, b])
        feats = np.stack([r_all * is_own, is_own, r_all * (1 - is_own), 1 - is_own], axis=1)

        def gap(t: FloatArray) -> float:
            if t[1] == 0 or t[3] == 0:
                return float("nan")
            return float(t[0] / t[1] - t[2] / t[3])

        point, samples = bootstrap_additive(
            {"gap": AdditiveStat(feats, gap)}, n, config.n_bootstrap, config.seed
        )
        est = Estimate.from_samples(point["gap"], samples["gap"], config.ci_level, n)
        p = _welch_p(a, b)
        n_own, n_other = a.size, b.size
        unit = "label steps" if task.is_ordinal else f"'{task.positive_label}' rate"
        what = f"scores its own family {est.fmt(signed=True)} {unit} higher (relative to humans) than other generators"
    status = shift_status(
        est.value, p, config.self_pref_gap_warn, config.self_pref_gap_fail, config.significance
    )
    summary = f"Relative to human labels, the judge {what} (p = {p:.3g}; family '{family}')."
    return ProbeResult(
        probe_id=PROBE_ID,
        title=TITLE,
        status=status,
        summary=summary,
        headline_name="self-preference gap (judge − human residual)",
        headline=est,
        details={
            "family": family,
            "p_value": p,
            "n_own": n_own,
            "n_other": n_other,
            "mean_residual_by_generator": {
                g: {"mean": float(np.mean(v)), "n": len(v)} for g, v in sorted(by_generator.items())
            },
        },
        recommendation=(
            "Use a judge from a different model family than the systems being compared, or a "
            "panel of judges from several families."
            if status not in ("PASS", "SKIP")
            else "No action needed."
        ),
        n_items=len(items),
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
