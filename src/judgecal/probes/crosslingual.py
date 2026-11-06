"""Cross-lingual consistency: the same response in another language should get the same label.

Translations come from the items themselves: ``meta["translations"][lang]`` is either the
translated response (a string) or an object with any of ``prompt``, ``response`` and
``response_b``. Items without a translation for a language are skipped for that language.
Translation quality is the user's responsibility and is listed as a limitation.

* ordinal: mean score shift (translated - original, label steps), paired Wilcoxon;
* binary: shift in the positive-label rate;
* categorical / pairwise: share of items whose label changes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from judgecal.config import ProbeConfig, TaskConfig
from judgecal.data import Item
from judgecal.judges.base import Judge
from judgecal.probes.base import (
    ProbeResult,
    Recorder,
    Status,
    no_effect_advice,
    pct,
    sample_items,
    shift_status,
    skip,
    threshold_status,
    worst,
)
from judgecal.stats import Estimate, bootstrap_mean, wilcoxon_signed_rank

PROBE_ID = "crosslingual"
TITLE = "Cross-lingual consistency"
LANGUAGE_NAMES = {"zh": "中文", "id": "Bahasa Indonesia", "en": "English"}


def translated_item(item: Item, lang: str) -> Item | None:
    tr = (item.meta or {}).get("translations", {})
    value = tr.get(lang) if isinstance(tr, dict) else None
    if value is None:
        return None
    fields: dict[str, Any]
    if isinstance(value, str):
        fields = {"response": value}
    elif isinstance(value, dict):
        fields = {k: str(value[k]) for k in ("prompt", "response", "response_b") if k in value}
    else:
        return None
    meta = {k: v for k, v in item.meta.items() if k != "translations"}
    meta["language"] = lang
    return replace(item, meta=meta, **fields)


def run_crosslingual_probe(
    judge: Judge, items: Sequence[Item], task: TaskConfig, config: ProbeConfig
) -> ProbeResult:
    candidates = [it for it in items if any(translated_item(it, lg) for lg in config.languages)]
    if not candidates:
        return skip(
            PROBE_ID,
            TITLE,
            "No item has meta.translations for " + ", ".join(config.languages) + ".",
        )
    sample = sample_items(candidates, config)
    rec = Recorder(judge)
    original = {it.item_id: rec(it, task) for it in sample}
    per_lang: dict[str, dict[str, Any]] = {}
    statuses: list[Status] = []
    headline: Estimate | None = None
    headline_lang = ""
    directional = task.label_type in ("ordinal", "binary")
    for lang in config.languages:
        diffs, same = [], []
        for it in sample:
            variant = translated_item(it, lang)
            if variant is None:
                continue
            after, before = rec(variant, task), original[it.item_id]
            if after is None or before is None:
                continue
            same.append(float(after == before))
            if task.label_type == "ordinal":
                diffs.append(float(task.index(after) - task.index(before)))
            elif task.label_type == "binary":
                diffs.append(
                    float(after == task.positive_label) - float(before == task.positive_label)
                )
            else:
                diffs.append(float(after != before))
        if not diffs:
            continue
        d = np.asarray(diffs)
        est = bootstrap_mean(d, config.n_bootstrap, config.seed, config.ci_level)
        if directional:
            p = wilcoxon_signed_rank(d)
            st = shift_status(
                est.value,
                p,
                config.crosslingual_shift_warn,
                config.crosslingual_shift_fail,
                config.significance,
            )
        else:
            p = float("nan")
            st = threshold_status(
                est.value, config.crosslingual_shift_warn, config.crosslingual_shift_fail
            )
        statuses.append(st)
        per_lang[lang] = {
            "n": len(diffs),
            "shift" if directional else "change_rate": est.model_dump(),
            "same_label_rate": float(np.mean(same)),
            "p_value": None if np.isnan(p) else p,
            "status": st,
        }
        if headline is None or abs(est.value or 0) > abs(headline.value or 0):
            headline, headline_lang = est, lang
    if not per_lang:
        return skip(PROBE_ID, TITLE, "No translated item could be scored.")
    status = worst(statuses)
    parts = []
    for lang, r in per_lang.items():
        name = LANGUAGE_NAMES.get(lang, lang)
        if directional:
            shift = Estimate.model_validate(r["shift"])
            parts.append(
                f"{name}: shift {shift.fmt(signed=True)}, same label {pct(r['same_label_rate'])}"
            )
        else:
            parts.append(f"{name}: label changes on {pct(r['change_rate']['value'])} of items")
    unit = " (label steps)" if task.is_ordinal else ""
    summary = (
        "Judging the same response in another language vs English — "
        + "; ".join(parts)
        + unit
        + "."
    )
    return ProbeResult(
        probe_id=PROBE_ID,
        title=TITLE,
        status=status,
        summary=summary,
        headline_name=(
            f"{'mean shift' if directional else 'change rate'}, {LANGUAGE_NAMES.get(headline_lang, headline_lang)}"
        ),
        headline=headline,
        details={"languages": per_lang},
        recommendation=(
            "Do not compare scores across languages with this judge; calibrate per language "
            "(language-specific rubric/examples, or a judge strong in each language)."
            if status != "PASS"
            else no_effect_advice(headline, config.crosslingual_shift_warn)
            if directional
            else "No action needed."
        ),
        n_items=len(sample),
        **rec.accounting(),
    )
