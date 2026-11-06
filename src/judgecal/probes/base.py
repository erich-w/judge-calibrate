"""Probe result type, sampling and shared helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from judgecal.config import PAIRWISE_A, PAIRWISE_B, ProbeConfig, TaskConfig
from judgecal.data import Item, Usage
from judgecal.judges.base import Judge
from judgecal.stats import Estimate

Status = Literal["PASS", "WARN", "FAIL", "SKIP"]
STATUS_ORDER = {"SKIP": 0, "PASS": 1, "WARN": 2, "FAIL": 3}


class ProbeResult(BaseModel):
    """Outcome of one bias probe, in the same shape as a check."""

    model_config = ConfigDict(frozen=True)

    probe_id: str
    title: str
    status: Status
    summary: str
    headline_name: str = ""
    headline: Estimate | None = None
    details: dict[str, Any] = {}
    recommendation: str = ""
    n_items: int = 0
    calls: int = 0
    cached_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    latency_s: float = 0.0
    unparseable: int = 0


def skip(probe_id: str, title: str, reason: str) -> ProbeResult:
    return ProbeResult(probe_id=probe_id, title=title, status="SKIP", summary=reason)


def worst(statuses: Sequence[Status]) -> Status:
    return max(statuses, key=lambda s: STATUS_ORDER[s]) if statuses else "PASS"


def sample_items(items: Sequence[Item], config: ProbeConfig) -> list[Item]:
    """Deterministic sample of ``config.sample_size`` items (all of them if fewer)."""
    ordered = sorted(items, key=lambda it: it.item_id)
    if len(ordered) <= config.sample_size:
        return ordered
    rng = np.random.default_rng(config.seed)
    idx = np.sort(rng.choice(len(ordered), size=config.sample_size, replace=False))
    return [ordered[i] for i in idx]


def threshold_status(value: float | None, warn: float, fail: float) -> Status:
    """Higher is worse."""
    if value is None:
        return "PASS"
    if value >= fail:
        return "FAIL"
    if value >= warn:
        return "WARN"
    return "PASS"


def shift_status(
    shift: float | None, p_value: float, warn: float, fail: float, significance: float
) -> Status:
    """A systematic shift only counts when it is statistically distinguishable from zero."""
    if shift is None or p_value >= significance:
        return "PASS"
    return threshold_status(abs(shift), warn, fail)


def no_effect_advice(estimate: Estimate | None, warn: float) -> str:
    """Advice for a shift probe that passed: not detected is not the same as ruled out."""
    if estimate is not None and estimate.ci_low is not None and estimate.ci_high is not None:
        if max(abs(estimate.ci_low), abs(estimate.ci_high)) >= warn:
            return (
                f"Inconclusive: no significant effect, but the CI still allows one above {warn}. "
                "Use more items before relying on this."
            )
    return "No action needed."


def swap_pairwise(label: str | None) -> str | None:
    """Map a verdict given on swapped responses back to the original order (A<->B, tie stays)."""
    if label == PAIRWISE_A:
        return PAIRWISE_B
    if label == PAIRWISE_B:
        return PAIRWISE_A
    return label


def swapped_item(item: Item) -> Item:
    return Item(
        item_id=item.item_id,
        prompt=item.prompt,
        response=item.response_b or "",
        reference=item.reference,
        response_b=item.response,
        generator=item.generator_b,
        generator_b=item.generator,
        meta=item.meta,
    )


@dataclass
class Recorder:
    """Wraps a judge to account for calls, tokens, latency and unparseable outputs."""

    judge: Judge
    usage: Usage = field(default_factory=Usage)
    unparseable: int = 0

    def __call__(self, item: Item, task: TaskConfig, run: int = 0) -> str | None:
        out = self.judge.judge(item, task, run=run)
        self.usage = self.usage + out.usage
        if out.label is None:
            self.unparseable += 1
        return out.label

    def accounting(self) -> dict[str, Any]:
        return {
            "calls": self.usage.calls,
            "cached_calls": self.usage.cached_calls,
            "tokens_in": self.usage.tokens_in,
            "tokens_out": self.usage.tokens_out,
            "latency_s": self.usage.latency_s,
            "unparseable": self.unparseable,
        }


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"
