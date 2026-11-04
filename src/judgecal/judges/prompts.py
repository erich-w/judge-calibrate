"""Default prompt templates (plain ``str.format`` with named fields; no Jinja).

Available fields: ``{prompt}``, ``{response}``, ``{response_b}``, ``{reference}``,
``{reference_block}`` (a labelled reference section, or empty), ``{criterion}``,
``{scale}`` (human-readable description of the allowed labels, in display order),
``{labels}`` (comma-separated allowed labels, in display order) and ``{output_instructions}``.
"""

from __future__ import annotations

import hashlib
import string

from judgecal.config import PAIRWISE_TIE, TaskConfig
from judgecal.data import Item
from judgecal.errors import JudgeCalInputError

FIELDS = frozenset(
    {
        "prompt",
        "response",
        "response_b",
        "reference",
        "reference_block",
        "criterion",
        "scale",
        "labels",
        "output_instructions",
    }
)

DEFAULT_SYSTEM = (
    "You are a careful, impartial evaluator. Judge only the content against the stated "
    "criterion. Do not let response length, formatting, or the order in which responses are "
    "shown influence your judgement."
)

SINGLE_TEMPLATE = """Evaluate the response to the user's prompt.

Criterion: {criterion}

[Prompt]
{prompt}
{reference_block}
[Response]
{response}

{scale}

{output_instructions}"""

PAIRWISE_TEMPLATE = """Compare two responses to the same user prompt and decide which is better.

Criterion: {criterion}

[Prompt]
{prompt}
{reference_block}
[Response A]
{response}

[Response B]
{response_b}

{scale}

{output_instructions}"""


def default_template(task: TaskConfig) -> str:
    return PAIRWISE_TEMPLATE if task.label_type == "pairwise" else SINGLE_TEMPLATE


def describe_scale(task: TaskConfig) -> str:
    shown = ", ".join(task.shown_labels)
    if task.label_type == "ordinal":
        return (
            f"Allowed scores (listed in this order): {shown}. "
            f"{task.labels[0]} is the worst and {task.labels[-1]} is the best."
        )
    if task.label_type == "binary":
        return f"Allowed labels: {shown}. Use {task.positive_label} if the response meets the criterion."
    if task.label_type == "pairwise":
        out = "Allowed verdicts: A (Response A is better), B (Response B is better)"
        if task.has_tie:
            out += f", {PAIRWISE_TIE} (they are equally good)"
        return out + "."
    return f"Allowed labels (choose exactly one): {shown}."


def output_instructions(task: TaskConfig) -> str:
    return (
        'Reply with a single JSON object and nothing else: {"reasoning": "<one or two '
        'sentences>", "label": "<one of: ' + ", ".join(task.shown_labels) + '>"}'
    )


def template_fields(template: str) -> set[str]:
    fields = set()
    for _, name, _, _ in string.Formatter().parse(template):
        if name is not None:
            fields.add(name)
    return fields


def validate_template(template: str) -> None:
    fields = template_fields(template)
    unknown = fields - FIELDS
    if unknown or any(f == "" or f.isdigit() for f in fields):
        raise JudgeCalInputError(
            f"prompt template uses unknown or positional fields {sorted(unknown or fields)}; "
            f"allowed: {sorted(FIELDS)}"
        )


def render_prompt(template: str, item: Item, task: TaskConfig) -> str:
    validate_template(template)
    reference_block = f"\n[Reference answer]\n{item.reference}\n" if item.reference else ""
    return template.format(
        prompt=item.prompt,
        response=item.response,
        response_b=item.response_b or "",
        reference=item.reference or "",
        reference_block=reference_block,
        criterion=task.criterion,
        scale=describe_scale(task),
        labels=", ".join(task.shown_labels),
        output_instructions=output_instructions(task),
    )


def text_hash(*parts: str) -> str:
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()
