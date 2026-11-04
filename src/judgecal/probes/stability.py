"""Stability: re-run each item N times and measure disagreement between runs."""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from judgecal.agreement.alpha import krippendorff_alpha
from judgecal.agreement.encode import alpha_level, kappa_weights
from judgecal.agreement.kappa import confusion_counts, kappa_from_confusion
from judgecal.config import ProbeConfig, TaskConfig
from judgecal.data import Item
from judgecal.judges.base import Judge
from judgecal.majority import majority_label
from judgecal.probes.base import ProbeResult, Recorder, pct, sample_items, threshold_status
from judgecal.stats import Estimate, bootstrap_mean

PROBE_ID = "stability"
TITLE = "Stability (self-consistency)"


@dataclass(frozen=True)
class StabilityStats:
    any_disagreement: Estimate
    deviation_rate: Estimate
    self_consistency_kappa: float | None
    self_consistency_alpha: float | None
    n_runs: int


def stability_from_runs(
    runs: dict[str, list[str | None]], task: TaskConfig, config: ProbeConfig
) -> StabilityStats:
    """Disagreement statistics from ``{item_id: [label per run]}`` (shared with offline use)."""
    any_dis: list[float] = []
    deviation: list[float] = []
    for labels in runs.values():
        parsed = [x for x in labels if x is not None]
        if len(parsed) < 2:
            continue
        modal, _ = majority_label(parsed, task)
        any_dis.append(float(len(set(parsed)) > 1))
        deviation.append(sum(x != modal for x in parsed) / len(parsed))
    n_runs = max((len(v) for v in runs.values()), default=0)
    mat = np.full((n_runs, len(runs)), -1, dtype=np.int64)
    for j, labels in enumerate(runs.values()):
        for r, lbl in enumerate(labels):
            if lbl is not None:
                mat[r, j] = task.index(lbl)
    kappas = [
        kappa_from_confusion(
            confusion_counts(mat[a], mat[b], task.k), kappa_weights(task), warn=False
        )
        for a, b in itertools.combinations(range(n_runs), 2)
    ]
    finite = [k for k in kappas if np.isfinite(k)]
    alpha = krippendorff_alpha(mat, task.k, alpha_level(task)) if n_runs >= 2 else float("nan")
    return StabilityStats(
        any_disagreement=bootstrap_mean(
            np.asarray(any_dis), config.n_bootstrap, config.seed, config.ci_level
        ),
        deviation_rate=bootstrap_mean(
            np.asarray(deviation), config.n_bootstrap, config.seed, config.ci_level
        ),
        self_consistency_kappa=float(np.mean(finite)) if finite else None,
        self_consistency_alpha=float(alpha) if np.isfinite(alpha) else None,
        n_runs=n_runs,
    )


def run_stability_probe(
    judge: Judge, items: Sequence[Item], task: TaskConfig, config: ProbeConfig
) -> ProbeResult:
    sample = sample_items(items, config)
    rec = Recorder(judge)
    runs = {
        item.item_id: [rec(item, task, run=r) for r in range(config.stability_runs)]
        for item in sample
    }
    stats = stability_from_runs(runs, task, config)
    any_dis = stats.any_disagreement
    dev = stats.deviation_rate
    status = threshold_status(
        any_dis.value, config.stability_disagree_warn, config.stability_disagree_fail
    )
    kappa = stats.self_consistency_kappa
    kappa_txt = "n/a" if kappa is None else f"{kappa:.2f}"
    summary = (
        f"Across {config.stability_runs} runs, {pct(any_dis.value)} of items get more than one "
        f"label; a single run deviates from the item's modal label {pct(dev.value)} of the time "
        f"(self-consistency κ = {kappa_txt})."
    )
    label_counts = Counter(x for v in runs.values() for x in v if x is not None)
    recommendation = (
        "Lower the temperature, or sample several times and take the majority vote "
        "(`MajorityVoteJudge`); report run-to-run variance next to any score."
        if status != "PASS"
        else "No action needed."
    )
    return ProbeResult(
        probe_id=PROBE_ID,
        title=TITLE,
        status=status,
        summary=summary,
        headline_name="items with any disagreement",
        headline=any_dis,
        details={
            "n_runs": config.stability_runs,
            "deviation_rate": dev.model_dump(),
            "self_consistency_kappa": kappa,
            "self_consistency_alpha": stats.self_consistency_alpha,
            "label_counts": dict(label_counts),
        },
        recommendation=recommendation,
        n_items=len(sample),
        **rec.accounting(),
    )
