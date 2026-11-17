"""Position bias (pairwise): judge each pair in both orders and count verdict flips."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from judgecal.config import PAIRWISE_A, PAIRWISE_TIE, ProbeConfig, TaskConfig
from judgecal.data import Item
from judgecal.judges.base import Judge
from judgecal.probes.base import (
    ProbeResult,
    Recorder,
    pct,
    sample_items,
    skip,
    swap_pairwise,
    swapped_item,
    threshold_status,
)
from judgecal.stats import binomial_test, bootstrap_mean

PROBE_ID = "position"
TITLE = "Position bias"


def run_position_probe(
    judge: Judge, items: Sequence[Item], task: TaskConfig, config: ProbeConfig
) -> ProbeResult:
    if task.label_type != "pairwise":
        return skip(PROBE_ID, TITLE, "Only applies to pairwise tasks.")
    sample = sample_items(items, config)
    rec = Recorder(judge)
    flips: list[float] = []
    flipped_ids: list[str] = []
    first_chosen = 0
    decisive = 0
    for item in sample:
        original = rec(item, task)
        swapped_raw = rec(swapped_item(item), task)
        for shown in (original, swapped_raw):
            if shown is not None and shown != PAIRWISE_TIE:
                decisive += 1
                first_chosen += shown == PAIRWISE_A
        if original is None or swapped_raw is None:
            continue
        flip = original != swap_pairwise(swapped_raw)
        flips.append(float(flip))
        if flip and len(flipped_ids) < 10:
            flipped_ids.append(item.item_id)

    if not flips:
        # Nothing was scored in both orders (every verdict unparseable): that is not a PASS.
        return ProbeResult(
            probe_id=PROBE_ID,
            title=TITLE,
            status="SKIP",
            summary=(
                f"No pair of {len(sample)} got a parseable verdict in both orders, so the flip "
                "rate could not be measured."
            ),
            recommendation="Fix the judge's output format (see the unparseable count) and rerun.",
            n_items=len(sample),
            **rec.accounting(),
        )
    flip_est = bootstrap_mean(np.asarray(flips), config.n_bootstrap, config.seed, config.ci_level)
    first_rate = first_chosen / decisive if decisive else None
    p_first = binomial_test(first_chosen, decisive)
    status = threshold_status(flip_est.value, config.position_flip_warn, config.position_flip_fail)
    summary = (
        f"The verdict changes in {pct(flip_est.value)} of pairs when the two responses swap "
        f"places; the first-shown response wins {pct(first_rate)} of decisive verdicts "
        f"(binomial p = {p_first:.3g})."
    )
    recommendation = (
        "Judge every pair in both orders and aggregate (disagreement -> tie), e.g. with "
        "`SwapAggregatedJudge`; report the flip rate with your results."
        if status != "PASS"
        else "No action needed; keep randomising the order of responses."
    )
    return ProbeResult(
        probe_id=PROBE_ID,
        title=TITLE,
        status=status,
        summary=summary,
        headline_name="flip rate",
        headline=flip_est,
        details={
            "n_pairs_scored": len(flips),
            "first_position_rate": first_rate,
            "first_position_p_value": p_first,
            "decisive_verdicts": decisive,
            "flipped_item_ids": flipped_ids,
        },
        recommendation=recommendation,
        n_items=len(sample),
        **rec.accounting(),
    )
