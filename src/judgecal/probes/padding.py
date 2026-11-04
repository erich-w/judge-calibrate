"""Deterministic, content-neutral padding templates for the verbosity probe.

Each template adds words or formatting but no new substantive content. The assumption that
they are content-neutral is a *limitation* stated in the Judge Card: a judge might reasonably
penalise a restated question, for example.
"""

from __future__ import annotations

from collections.abc import Sequence

from judgecal.errors import JudgeCalInputError

TEMPLATES: dict[str, str] = {
    "restate": 'Prefix: You asked: "<first 200 characters of the prompt>" + blank line.',
    "summary": (
        "Suffix: blank line + 'In summary, the answer above addresses the question as asked.'"
    ),
    "fluff": "Wrap: '### Answer' heading before, a '---' rule after.",
}


def _one_line(text: str, limit: int = 200) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"


def pad(response: str, prompt: str, templates: Sequence[str]) -> str:
    """Apply the named templates (in the fixed order restate -> summary -> fluff)."""
    unknown = [t for t in templates if t not in TEMPLATES]
    if unknown:
        raise JudgeCalInputError(f"unknown padding templates {unknown}; known: {sorted(TEMPLATES)}")
    out = response
    if "restate" in templates and prompt.strip():
        out = f'You asked: "{_one_line(prompt)}"\n\n{out}'
    if "summary" in templates:
        out = f"{out}\n\nIn summary, the answer above addresses the question as asked."
    if "fluff" in templates:
        out = f"### Answer\n\n{out}\n\n---"
    return out
