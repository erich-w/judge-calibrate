"""Strict output parsing: a JSON object with a ``label`` key, or a regex with one group.

A parsed value only counts if it maps onto one of the task's labels; anything else is
unparseable (``None``).
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from judgecal.config import TaskConfig

OutputFormat = Literal["json", "regex"]
JSON_KEYS = ("label", "verdict", "score", "answer")
DEFAULT_LABEL_PATTERN = r"""(?i)["']?(?:label|verdict|score)["']?\s*[:=]\s*["']?([^\s"',}\]]+)"""
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_OBJECT = re.compile(r"\{[^{}]*\}", re.DOTALL)


def _json_candidates(text: str) -> list[Any]:
    out: list[Any] = []
    blocks = _FENCE.findall(text) or [text]
    for block in blocks:
        stripped = block.strip()
        for candidate in [stripped, *_OBJECT.findall(stripped)]:
            try:
                out.append(json.loads(candidate))
            except (json.JSONDecodeError, ValueError):
                continue
    return out


def parse_label(
    text: str | None,
    task: TaskConfig,
    output: OutputFormat = "json",
    pattern: str | None = None,
) -> str | None:
    """Extract a task label from raw model output, or ``None`` if there is no valid one."""
    if not text:
        return None
    if output == "json":
        for obj in _json_candidates(text):
            if isinstance(obj, dict):
                for key in JSON_KEYS:
                    if key in obj and not isinstance(obj[key], (dict, list)):
                        label = task.canonicalize(obj[key])
                        if label is not None:
                            return label
        pattern = pattern or DEFAULT_LABEL_PATTERN
    regex = re.compile(pattern or DEFAULT_LABEL_PATTERN)
    for match in regex.finditer(text):
        raw = match.group(1) if regex.groups else match.group(0)
        label = task.canonicalize(raw)
        if label is not None:
            return label
    return None
