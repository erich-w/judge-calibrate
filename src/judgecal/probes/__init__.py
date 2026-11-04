"""Bias probes that need a live judge (simulated or LLM)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from judgecal.config import ProbeConfig, TaskConfig
from judgecal.data import Item
from judgecal.errors import JudgeCalInputError
from judgecal.judges.base import Judge
from judgecal.probes.base import ProbeResult, sample_items
from judgecal.probes.crosslingual import run_crosslingual_probe
from judgecal.probes.position import run_position_probe
from judgecal.probes.scale import run_scale_probe, scale_variants
from judgecal.probes.self_pref import run_self_preference_probe, self_preference_from_labels
from judgecal.probes.stability import run_stability_probe
from judgecal.probes.verbosity import run_verbosity_probe

ProbeFn = Callable[[Judge, Sequence[Item], TaskConfig, ProbeConfig], ProbeResult]

PROBES: dict[str, ProbeFn] = {
    "position": run_position_probe,
    "verbosity": run_verbosity_probe,
    "stability": run_stability_probe,
    "scale": run_scale_probe,
    "crosslingual": run_crosslingual_probe,
}
DEFAULT_PROBES = ("position", "verbosity", "stability", "scale")
NEEDS_HUMAN = ("self_preference",)
ALL_PROBES = (*PROBES, *NEEDS_HUMAN)


def calls_per_item(probe: str, task: TaskConfig, config: ProbeConfig) -> int:
    """Upper bound on judge calls per sampled item (cached repeats are free)."""
    if probe == "position":
        return 2 if task.label_type == "pairwise" else 0
    if probe == "verbosity":
        return 2
    if probe == "stability":
        return config.stability_runs
    if probe == "scale":
        return 1 + len(scale_variants(task)) if task.label_type == "ordinal" else 0
    if probe == "crosslingual":
        return 1 + len(config.languages)
    if probe == "self_preference":
        return 1
    raise JudgeCalInputError(f"unknown probe {probe!r}; available: {sorted(ALL_PROBES)}")


@dataclass(frozen=True)
class CostEstimate:
    calls: int
    tokens_in: int
    tokens_out: int
    per_probe: dict[str, int]


def estimate_cost(
    judge: Judge,
    items: Sequence[Item],
    task: TaskConfig,
    probes: Sequence[str],
    config: ProbeConfig,
) -> CostEstimate:
    """Estimated calls and tokens (before retries) for running ``probes``."""
    sample = sample_items(items, config)
    per_probe = {p: calls_per_item(p, task, config) * len(sample) for p in probes}
    calls = sum(per_probe.values())
    estimator = getattr(judge, "estimate_call_tokens", None)
    if estimator is None or not sample:
        return CostEstimate(calls, 0, 0, per_probe)
    pairs = [estimator(it, task) for it in sample]
    avg_in = sum(p[0] for p in pairs) / len(pairs)
    avg_out = sum(p[1] for p in pairs) / len(pairs)
    return CostEstimate(calls, int(avg_in * calls), int(avg_out * calls), per_probe)


def add_calls(est: CostEstimate, label: str, calls: int) -> CostEstimate:
    """Extend an estimate with ``calls`` more calls of the same average size."""
    if est.calls == 0:
        return CostEstimate(calls, 0, 0, {**est.per_probe, label: calls})
    scale = (est.calls + calls) / est.calls
    return CostEstimate(
        est.calls + calls,
        int(est.tokens_in * scale),
        int(est.tokens_out * scale),
        {**est.per_probe, label: calls},
    )


def run_probes(
    judge: Judge,
    items: Sequence[Item],
    task: TaskConfig,
    probes: Sequence[str] = DEFAULT_PROBES,
    config: ProbeConfig | None = None,
    *,
    human: Mapping[str, Sequence[str]] | None = None,
) -> list[ProbeResult]:
    """Run the named probes. ``self_preference`` also needs ``human`` labels per item."""
    cfg = config or ProbeConfig()
    unknown = [p for p in probes if p not in ALL_PROBES]
    if unknown:
        raise JudgeCalInputError(f"unknown probes {unknown}; available: {sorted(ALL_PROBES)}")
    out = []
    for p in probes:
        if p == "self_preference":
            if not human:
                raise JudgeCalInputError("the self_preference probe needs human labels")
            out.append(run_self_preference_probe(judge, items, task, cfg, human))
        else:
            out.append(PROBES[p](judge, items, task, cfg))
    return out


__all__ = [
    "ALL_PROBES",
    "DEFAULT_PROBES",
    "PROBES",
    "CostEstimate",
    "ProbeResult",
    "estimate_cost",
    "run_probes",
    "sample_items",
    "self_preference_from_labels",
]
