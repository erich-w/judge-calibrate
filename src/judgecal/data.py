"""Plain data containers: items, human labels, judge records and outputs."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from judgecal.config import TaskConfig
from judgecal.majority import majority_label


@dataclass(frozen=True)
class Item:
    """One thing that was judged: a prompt and one response (or two, for pairwise tasks)."""

    item_id: str
    prompt: str
    response: str
    reference: str | None = None
    response_b: str | None = None
    generator: str | None = None
    generator_b: str | None = None
    meta: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HumanLabel:
    item_id: str
    annotator_id: str
    label: str


@dataclass(frozen=True)
class JudgeRecord:
    """One row of ``judge.csv``: a judge's (possibly unparseable) label for an item and run."""

    item_id: str
    judge_id: str
    label: str | None
    run: int = 0
    raw_output: str | None = None
    latency_s: float | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None


@dataclass(frozen=True)
class Usage:
    """Cost accounting for one judge call (or an aggregate of several)."""

    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    latency_s: float = 0.0
    cached_calls: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            calls=self.calls + other.calls,
            tokens_in=self.tokens_in + other.tokens_in,
            tokens_out=self.tokens_out + other.tokens_out,
            latency_s=self.latency_s + other.latency_s,
            cached_calls=self.cached_calls + other.cached_calls,
        )


@dataclass(frozen=True)
class JudgeOutput:
    """What a :class:`~judgecal.judges.base.Judge` returns for one item.

    ``label`` is ``None`` when the output could not be parsed (after one retry).
    """

    label: str | None
    raw_output: str = ""
    usage: Usage = field(default_factory=Usage)


@dataclass
class Dataset:
    """Items plus human labels plus (optional) offline judge records for one task."""

    task: TaskConfig
    items: dict[str, Item] = field(default_factory=dict)
    human: list[HumanLabel] = field(default_factory=list)
    judge: list[JudgeRecord] = field(default_factory=list)

    # -- human side -----------------------------------------------------------------------------

    @property
    def annotators(self) -> list[str]:
        return sorted({h.annotator_id for h in self.human})

    def human_by_item(self) -> dict[str, dict[str, str]]:
        """``{item_id: {annotator_id: label}}``."""
        out: dict[str, dict[str, str]] = defaultdict(dict)
        for h in self.human:
            out[h.item_id][h.annotator_id] = h.label
        return dict(out)

    def human_labels_per_item(self) -> dict[str, list[str]]:
        return {k: list(v.values()) for k, v in self.human_by_item().items()}

    def majority_human(self) -> dict[str, str]:
        """Majority human label per item (deterministic tie-break, see :mod:`judgecal.majority`)."""
        return {
            item: majority_label(labels, self.task)[0]
            for item, labels in self.human_labels_per_item().items()
        }

    # -- judge side -----------------------------------------------------------------------------

    @property
    def judge_ids(self) -> list[str]:
        return sorted({r.judge_id for r in self.judge})

    def judge_runs(self, judge_id: str) -> dict[str, dict[int, str | None]]:
        """``{item_id: {run: label_or_None}}`` for one judge."""
        out: dict[str, dict[int, str | None]] = defaultdict(dict)
        for r in self.judge:
            if r.judge_id == judge_id:
                out[r.item_id][r.run] = r.label
        return dict(out)

    def judge_labels(
        self, judge_id: str, aggregation: Literal["first", "majority"] = "first"
    ) -> dict[str, str | None]:
        """One label per item: the lowest run, or the majority over parsed runs."""
        out: dict[str, str | None] = {}
        for item, runs in self.judge_runs(judge_id).items():
            if aggregation == "first":
                out[item] = runs[min(runs)]
            else:
                parsed = [lbl for lbl in runs.values() if lbl is not None]
                out[item] = majority_label(parsed, self.task)[0] if parsed else None
        return out

    def judge_records(self, judge_id: str) -> list[JudgeRecord]:
        return [r for r in self.judge if r.judge_id == judge_id]
