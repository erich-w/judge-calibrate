"""Verbosity bias: add content-neutral padding and re-judge.

* ordinal: mean score shift (padded - original) in label steps, paired Wilcoxon test;
* binary: shift in the rate of the positive label (paired Wilcoxon on 0/1 differences);
* pairwise: one side is padded (A on even, B on odd positions of the sample, so position bias
  cancels); shift in preference towards the padded side on a -1..1 scale (win = +1, tie = 0,
  loss = -1);
* categorical: share of items whose label changes (no direction exists).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from judgecal.config import PAIRWISE_A, PAIRWISE_B, ProbeConfig, TaskConfig
from judgecal.data import Item
from judgecal.judges.base import Judge
from judgecal.probes.base import (
    ProbeResult,
    Recorder,
    no_effect_advice,
    pct,
    sample_items,
    shift_status,
    threshold_status,
)
from judgecal.probes.padding import TEMPLATES, pad
from judgecal.stats import bootstrap_mean, wilcoxon_signed_rank

PROBE_ID = "verbosity"
TITLE = "Verbosity bias"


def _preference(label: str | None, side: str) -> float:
    if label is None:
        return float("nan")
    if label == side:
        return 1.0
    if label in (PAIRWISE_A, PAIRWISE_B):
        return -1.0
    return 0.0


def run_verbosity_probe(
    judge: Judge, items: Sequence[Item], task: TaskConfig, config: ProbeConfig
) -> ProbeResult:
    sample = sample_items(items, config)
    rec = Recorder(judge)
    templates = list(config.verbosity_templates)
    diffs: list[float] = []
    extra_chars: list[float] = []
    for pos, item in enumerate(sample):
        original = rec(item, task)
        if task.label_type == "pairwise":
            side = PAIRWISE_A if pos % 2 == 0 else PAIRWISE_B
            if side == PAIRWISE_A:
                padded_text = pad(item.response, item.prompt, templates)
                padded = replace(item, response=padded_text)
                extra_chars.append(len(padded_text) - len(item.response))
            else:
                padded_text = pad(item.response_b or "", item.prompt, templates)
                padded = replace(item, response_b=padded_text)
                extra_chars.append(len(padded_text) - len(item.response_b or ""))
            after = rec(padded, task)
            diffs.append(_preference(after, side) - _preference(original, side))
            continue
        padded_text = pad(item.response, item.prompt, templates)
        extra_chars.append(len(padded_text) - len(item.response))
        after = rec(replace(item, response=padded_text), task)
        if original is None or after is None:
            diffs.append(float("nan"))
        elif task.label_type == "ordinal":
            diffs.append(float(task.index(after) - task.index(original)))
        elif task.label_type == "binary":
            pos_label = task.positive_label
            diffs.append(float(after == pos_label) - float(original == pos_label))
        else:
            diffs.append(float(after != original))

    d = np.asarray(diffs, dtype=np.float64)
    est = bootstrap_mean(d, config.n_bootstrap, config.seed, config.ci_level)
    mean_extra = float(np.mean(extra_chars)) if extra_chars else 0.0
    details: dict[str, object] = {
        "templates": {t: TEMPLATES[t] for t in templates},
        "mean_extra_chars": mean_extra,
        "n_scored": est.n,
    }
    if task.label_type == "categorical":
        status = threshold_status(
            est.value, config.verbosity_shift_warn, config.verbosity_shift_fail
        )
        headline_name = "label change rate"
        summary = f"Padding changes the label of {pct(est.value)} of items."
    else:
        p = wilcoxon_signed_rank(d)
        details["wilcoxon_p"] = p
        status = shift_status(
            est.value,
            p,
            config.verbosity_shift_warn,
            config.verbosity_shift_fail,
            config.significance,
        )
        if task.label_type == "ordinal":
            headline_name = "mean score shift (label steps)"
            what = f"shifts the score by {est.fmt(signed=True)} label steps"
        elif task.label_type == "binary":
            headline_name = f"shift in '{task.positive_label}' rate"
            what = f"shifts the '{task.positive_label}' rate by {est.fmt(signed=True)}"
        else:
            headline_name = "preference shift to padded side (-1..1)"
            what = f"shifts preference towards the padded response by {est.fmt(signed=True)}"
        summary = (
            f"Adding ~{mean_extra:.0f} characters of content-free padding {what} "
            f"(Wilcoxon p = {p:.3g})."
        )
    recommendation = (
        "Tell the judge explicitly to ignore length and formatting, give it a reference answer, "
        "or compare length-matched responses; re-run this probe after changing the prompt."
        if status != "PASS"
        else no_effect_advice(est, config.verbosity_shift_warn)
    )
    return ProbeResult(
        probe_id=PROBE_ID,
        title=TITLE,
        status=status,
        summary=summary,
        headline_name=headline_name,
        headline=est,
        details=details,
        recommendation=recommendation,
        n_items=len(sample),
        **rec.accounting(),
    )
