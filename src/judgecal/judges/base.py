"""The :class:`Judge` protocol."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol, runtime_checkable

from judgecal.config import TaskConfig
from judgecal.data import Item, JudgeOutput, JudgeRecord


@runtime_checkable
class Judge(Protocol):
    """Anything that can label an item for a task.

    ``run`` distinguishes repeated samples of the same item (stability probe, majority vote);
    implementations must treat ``(item, task, run)`` as the full input.
    """

    @property
    def judge_id(self) -> str: ...

    def judge(self, item: Item, task: TaskConfig, *, run: int = 0) -> JudgeOutput: ...


def judge_items(
    judge: Judge, items: Iterable[Item], task: TaskConfig, *, runs: int = 1
) -> list[JudgeRecord]:
    """Run a judge over items (``runs`` samples each) and return ``judge.csv``-style records."""
    out: list[JudgeRecord] = []
    for item in items:
        for run in range(runs):
            res = judge.judge(item, task, run=run)
            out.append(
                JudgeRecord(
                    item_id=item.item_id,
                    judge_id=judge.judge_id,
                    label=res.label,
                    run=run,
                    raw_output=res.raw_output,
                    latency_s=res.usage.latency_s,
                    tokens_in=res.usage.tokens_in,
                    tokens_out=res.usage.tokens_out,
                )
            )
    return out
