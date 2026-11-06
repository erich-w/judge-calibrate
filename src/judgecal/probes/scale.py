"""Scale sensitivity (ordinal): same rubric, scale presented in reverse order or as 1..2k.

Variant labels are mapped back to the original scale linearly by rank
(``index * (k - 1) / (k' - 1)``) before comparing.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from judgecal.agreement.correlation import spearman
from judgecal.config import ProbeConfig, TaskConfig
from judgecal.data import Item
from judgecal.judges.base import Judge
from judgecal.probes.base import (
    ProbeResult,
    Recorder,
    Status,
    no_effect_advice,
    sample_items,
    skip,
    worst,
)
from judgecal.stats import (
    Estimate,
    FloatArray,
    IntArray,
    bootstrap_generic,
    bootstrap_mean,
    wilcoxon_signed_rank,
)

PROBE_ID = "scale"
TITLE = "Scale sensitivity"


def scale_variants(task: TaskConfig) -> dict[str, TaskConfig]:
    variants = {"reversed order": task.with_display(tuple(reversed(task.labels)))}
    if task.is_numeric:
        k_alt = 2 * task.k
        alt = TaskConfig(
            label_type="ordinal",
            labels=tuple(range(1, k_alt + 1)),
            name=f"{task.name} (1-{k_alt})",
            criterion=task.criterion,
        )
        if alt.labels != task.labels:
            variants[f"1-{k_alt} scale"] = alt
    return variants


def run_scale_probe(
    judge: Judge, items: Sequence[Item], task: TaskConfig, config: ProbeConfig
) -> ProbeResult:
    if task.label_type != "ordinal":
        return skip(PROBE_ID, TITLE, "Only applies to ordinal tasks.")
    sample = sample_items(items, config)
    rec = Recorder(judge)
    base = np.asarray(
        [np.nan if (lbl := rec(it, task)) is None else task.index(lbl) for it in sample],
        dtype=np.float64,
    )
    results: dict[str, dict[str, object]] = {}
    statuses: list[Status] = []
    headline: Estimate | None = None
    headline_variant = ""
    for name, variant in scale_variants(task).items():
        mapped = []
        for it in sample:
            lbl = rec(it, variant)
            mapped.append(
                np.nan if lbl is None else variant.index(lbl) * (task.k - 1) / (variant.k - 1)
            )
        v = np.asarray(mapped, dtype=np.float64)
        ok = np.isfinite(base) & np.isfinite(v)
        x, y = base[ok], v[ok]

        def rho_fn(idx: IntArray, x: FloatArray = x, y: FloatArray = y) -> float:
            return spearman(x[idx], y[idx])

        rho = Estimate.from_samples(
            spearman(x, y),
            bootstrap_generic(rho_fn, x.size, config.n_bootstrap, config.seed),
            config.ci_level,
            int(x.size),
        )
        shift = bootstrap_mean(y - x, config.n_bootstrap, config.seed, config.ci_level)
        p = wilcoxon_signed_rank(y - x)
        st: Status = "PASS"
        if rho.value is not None and rho.value < config.scale_rho_fail:
            st = "FAIL"
        elif rho.value is not None and rho.value < config.scale_rho_warn:
            st = "WARN"
        if shift.value is not None and p < config.significance:
            if abs(shift.value) >= config.scale_shift_fail:
                st = "FAIL"
            elif abs(shift.value) >= config.scale_shift_warn:
                st = worst([st, "WARN"])
        statuses.append(st)
        results[name] = {
            "spearman": rho.model_dump(),
            "mean_shift": shift.model_dump(),
            "wilcoxon_p": p,
            "status": st,
        }
        if headline is None or abs(shift.value or 0) > abs(headline.value or 0):
            headline, headline_variant = shift, name
    status = worst(statuses)
    parts = []
    for name, r in results.items():
        rho_v = r["spearman"]["value"]  # type: ignore[index]
        sh = r["mean_shift"]["value"]  # type: ignore[index]
        rho_txt = "n/a" if rho_v is None else f"{rho_v:.2f}"
        sh_txt = "n/a" if sh is None else f"{sh:+.2f}"
        parts.append(f"{name}: ρ = {rho_txt}, mean shift {sh_txt}")
    summary = (
        "Re-scoring with a different scale presentation gives "
        + "; ".join(parts)
        + " (label steps of the original scale)."
    )
    recommendation = (
        "Anchor every scale point with a description in the rubric and keep the scale "
        "presentation fixed across experiments; do not compare scores across scale versions."
        if status != "PASS"
        else no_effect_advice(headline, config.scale_shift_warn)
    )
    return ProbeResult(
        probe_id=PROBE_ID,
        title=TITLE,
        status=status,
        summary=summary,
        headline_name=f"mean shift, {headline_variant} (label steps)",
        headline=headline,
        details={"variants": results},
        recommendation=recommendation,
        n_items=len(sample),
        **rec.accounting(),
    )
