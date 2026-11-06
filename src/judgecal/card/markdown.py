"""Render a :class:`~judgecal.card.model.JudgeCard` as one Markdown page."""

from __future__ import annotations

from typing import TYPE_CHECKING

from judgecal.agreement.report import METRIC_LABELS, AgreementReport
from judgecal.config import AgreementConfig, ProbeConfig
from judgecal.probes.padding import TEMPLATES

if TYPE_CHECKING:
    from judgecal.card.model import JudgeCard

STATUS_ICON = {"PASS": "✅ PASS", "WARN": "⚠️ WARN", "FAIL": "❌ FAIL", "SKIP": "⏭️ SKIP"}
VERDICT_ICON = {
    "RELIABLE": "✅",
    "USE WITH CAUTION": "⚠️",
    "UNRELIABLE": "❌",
    "INSUFFICIENT DATA": "❔",
}


def _esc(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(_esc(c) for c in row) + " |" for row in rows]
    return out


def _num(x: float | None, digits: int = 2, signed: bool = False) -> str:
    if x is None:
        return "n/a"
    return format(x, f"{'+' if signed else ''}.{digits}f")


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _header(card: JudgeCard) -> list[str]:
    a = card.agreement
    task = card.task
    rows = [
        [
            "Judge",
            f"`{card.judge.judge_id}`"
            + (
                f" ({card.judge.model})"
                if card.judge.model and card.judge.model != card.judge.judge_id
                else ""
            ),
        ],
        ["Prompt hash", f"`{card.judge.prompt_hash}`" if card.judge.prompt_hash else "n/a"],
        ["Task", f"{task.name} — {task.label_type}, labels {', '.join(task.labels)}"],
    ]
    if a is not None:
        rows.append(["Items", f"{a.n_items} with human labels ({a.n_scored} scored by the judge)"])
        rows.append(
            ["Human annotators", f"{a.n_annotators} ({a.labels_per_item:.2f} labels per item)"]
        )
    if card.probe_run is not None:
        rows.append(["Probe sample", f"{card.probe_run.config.sample_size} items per probe"])
    if card.judge.params:
        params = ", ".join(
            f"{k}={v}" for k, v in card.judge.params.items() if v not in (0, 0.0, None, {}, "")
        )
        if params:
            rows.append(["Judge parameters", params])
    rows.append(["Date", f"{card.created} (judge-calibrate {card.tool_version})"])
    return [f"# Judge Card — `{card.judge.judge_id}` on *{task.name}*", "", *_table(["", ""], rows)]


def _verdict(a: AgreementReport) -> list[str]:
    v = a.verdict
    lines = ["", f"## Verdict: {VERDICT_ICON[v.label]} **{v.label}**", ""]
    headline = f"**{v.headline_name} = {v.headline.fmt()}** (95% CI, n = {v.headline.n})"
    if a.ceiling is not None:
        c = a.ceiling
        headline += (
            f" · human ceiling (human vs other humans) **{c.loao_human.fmt()}**, "
            f"judge vs the same pool **{c.loao_judge.fmt()}**"
        )
    lines += [f"> {headline}", "", v.reason, "", f"**Recommendation:** {v.recommendation}"]
    return lines


def _agreement(a: AgreementReport) -> list[str]:
    lines = ["", "## Agreement with humans", ""]
    rows = []
    order = [
        "accuracy",
        "kappa",
        "weighted_kappa",
        "alpha",
        "spearman",
        "kendall",
        "mean_signed_error",
        "mean_abs_error",
    ]
    for key in order:
        if key in a.metrics:
            est = a.metrics[key]
            mark = " ★" if key == a.headline_key else ""
            rows.append(
                [METRIC_LABELS[key] + mark, est.fmt(signed=key == "mean_signed_error"), str(est.n)]
            )
    lines += _table(["Metric", "Value [95% CI]", "n"], rows)
    lines += ["", "★ headline metric used for the verdict."]
    notes = [
        f"{a.n_majority_ties} items had a tied human majority (tie-break: {a.tie_rule.rstrip('.')})"
    ]
    if a.n_unparseable:
        notes.append(f"{a.n_unparseable} items have an unparseable judge output and are excluded")
    if a.n_judge_missing:
        notes.append(f"{a.n_judge_missing} labelled items have no judge output")
    lines += ["", "Notes: " + "; ".join(notes) + "."]
    if "mean_signed_error" in a.metrics:
        mse = a.metrics["mean_signed_error"]
        if (
            mse.ci_low is not None
            and mse.ci_high is not None
            and (mse.ci_low > 0 or mse.ci_high < 0)
        ):
            direction = "more lenient" if mse.ci_low > 0 else "harsher"
            lines += [
                "",
                f"The judge is systematically **{direction}** than humans (mean signed error {mse.fmt(signed=True)} label points).",
            ]

    if a.ceiling is not None:
        c = a.ceiling
        m = c.metric_name
        lines += ["", "### Human ceiling", ""]
        rows = [
            [
                f"Human vs other humans, leave-one-annotator-out, item-weighted ({m})",
                c.loao_human.fmt(),
            ],
            [f"Judge vs the same remaining pool ({m})", c.loao_judge.fmt()],
            ["Judge − human (paired)", c.loao_diff.fmt(signed=True)],
            [
                f"Pairwise human–human {m}, overlap-weighted ({c.n_pairs} pairs)",
                c.human_pairwise.fmt(),
            ],
            ["Krippendorff's α, human pool (items the judge scored)", c.alpha_humans.fmt()],
            ["α with one human label per item swapped for the judge's", c.alpha_replaced.fmt()],
            ["α drop when the judge replaces a human", c.alpha_drop.fmt(signed=True)],
        ]
        lines += _table(["Comparison", "Value [95% CI]"], rows)
        drop = c.alpha_drop
        if drop.value is not None:
            if drop.ci_high is not None and drop.ci_high <= a.config.replacement_margin:
                msg = "Swapping a human for the judge does not lower α: on this data the judge behaves like another annotator."
            elif drop.ci_low is not None and drop.ci_low > a.config.replacement_margin:
                msg = "Swapping a human for the judge lowers α noticeably: the judge does not yet behave like another annotator."
            else:
                msg = "The replacement test is inconclusive at this sample size."
            lines += ["", msg]

    cm = a.confusion
    lines += ["", "### Confusion matrix (rows: majority human label, columns: judge)", ""]
    rows = [
        [f"**{lbl}**", *[str(x) for x in row]]
        for lbl, row in zip(cm.labels, cm.matrix, strict=True)
    ]
    lines += _table(["human \\ judge", *cm.labels], rows)
    if a.task.label_type != "ordinal":
        lines += [""]
        rows = [[s.label, _num(s.precision), _num(s.recall), str(s.support)] for s in cm.per_class]
        lines += _table(["Class", "Precision", "Recall", "Support (human)"], rows)
    if a.runs is not None:
        r = a.runs
        lines += [
            "",
            f"### Repeated runs in the judge file ({r.max_runs} runs, {r.n_items_multi_run} items)",
            "",
            *_table(
                ["", "Value [95% CI]"],
                [
                    ["Items whose runs disagree", r.any_disagreement.fmt()],
                    [f"{a.verdict.headline_name}, first run", r.headline_first_run.fmt()],
                    [
                        f"{a.verdict.headline_name}, majority vote over runs",
                        r.headline_majority_vote.fmt(),
                    ],
                ],
            ),
        ]
    return lines


def _probes(card: JudgeCard) -> list[str]:
    results = card.probes
    lines = ["", "## Bias probes", ""]
    if not results:
        return [*lines, "Not run (probes need a live judge: `judgecal probe ...`)."]
    rows = []
    for r in results:
        rows.append(
            [
                r.title,
                STATUS_ICON[r.status],
                r.headline_name or "—",
                r.headline.fmt(signed="shift" in r.headline_name or "gap" in r.headline_name)
                if r.headline
                else "—",
                r.recommendation or "—",
            ]
        )
    lines += _table(["Probe", "Status", "Headline", "Value [95% CI]", "Recommendation"], rows)
    lines += [""]
    lines += [
        f"- **{r.title}**: skipped — {r.summary}"
        if r.status == "SKIP"
        else f"- **{r.title}** ({r.n_items} items): {r.summary}"
        for r in results
    ]
    if card.probe_run is None:
        lines += ["", "Live probes not run (they need a judge: `judgecal probe ...`)."]
    return lines


def _slices(a: AgreementReport) -> list[str]:
    worst = a.worst_slices()
    lines = ["", f"## Where the judge is worst (top {a.config.top_slices} slices)", ""]
    if not worst:
        return [*lines, f"No slice has at least {a.config.min_slice_size} scored items."]
    lines += [f"Error metric: {a.slice_error_metric}.", ""]
    rows = [
        [f"{s.dimension} = {s.value}", str(s.n), s.error.fmt(), _pct(s.accuracy), _num(s.agreement)]
        for s in worst
    ]
    lines += _table(["Slice", "n", "Error [95% CI]", "Exact agreement", "κ in slice"], rows)
    return lines


def _cost(card: JudgeCard) -> list[str]:
    lines = ["", "## Cost and latency", ""]
    rows = []
    if card.agreement is not None:
        c = card.agreement.cost
        tokens = (
            "n/a"
            if not (c.tokens_in or c.tokens_out)
            else f"{c.tokens_in or 0:,} in / {c.tokens_out or 0:,} out"
        )
        latency = (
            "n/a"
            if not c.latency_mean_s
            else f"mean {c.latency_mean_s:.2f}s, p50 {c.latency_p50_s:.2f}s, p95 {c.latency_p95_s:.2f}s"
        )
        rows.append(
            ["Offline judge outputs", f"{c.n_calls:,}", str(c.n_unparseable), tokens, latency]
        )
    if card.probe_run is not None:
        res = card.probe_run.results
        calls = sum(r.calls for r in res)
        cached = sum(r.cached_calls for r in res)
        tok_in, tok_out = sum(r.tokens_in for r in res), sum(r.tokens_out for r in res)
        secs = sum(r.latency_s for r in res)
        rows.append(
            [
                "Probes (live)",
                f"{calls:,} ({cached:,} cached)",
                str(sum(r.unparseable for r in res)),
                f"{tok_in:,} in / {tok_out:,} out" if tok_in or tok_out else "n/a",
                f"total {secs:.1f}s" if secs else "n/a",
            ]
        )
    lines += _table(["Source", "Calls", "Unparseable", "Tokens", "Latency"], rows)
    return lines


def _mitigations(card: JudgeCard) -> list[str]:
    if not card.mitigations:
        return []
    lines = ["", "## Mitigations (before → after)", ""]
    rows = [
        [
            m.name,
            m.metric,
            m.before.fmt(),
            m.after.fmt(),
            f"×{1 + m.extra_calls_per_item:g}",
            m.notes or m.description,
        ]
        for m in card.mitigations
    ]
    lines += _table(["Mitigation", "Metric", "Before", "After", "Calls per item", "Notes"], rows)
    return lines


def _thresholds(card: JudgeCard) -> list[str]:
    lines = ["", "## Thresholds, templates and limitations", ""]
    a_cfg: AgreementConfig | None = card.agreement.config if card.agreement else None
    p_cfg: ProbeConfig | None = card.probe_run.config if card.probe_run else None
    if a_cfg is not None:
        lines += [
            f"- **Verdict bands** (headline metric): < {a_cfg.unreliable_below} → UNRELIABLE; "
            f"{a_cfg.unreliable_below}–{a_cfg.reliable_at} → USE WITH CAUTION; ≥ {a_cfg.reliable_at} "
            "and leave-one-out judge agreement ≥ the lower CI bound of the human ceiling → RELIABLE.",
            f"- **Statistics:** {int(a_cfg.ci_level * 100)}% percentile bootstrap CIs, "
            f"{a_cfg.n_bootstrap:,} resamples of *items* (all labels of an item move together), seed {a_cfg.seed}. "
            "κ is quadratic-weighted for ordinal labels; α uses the ordinal metric for ordinal labels, nominal otherwise.",
            f"- **Majority label:** {card.agreement.tie_rule if card.agreement else ''}",
            f"- **Judge runs:** `{a_cfg.judge_aggregation}` run used per item.",
            f"- **Replacement test:** an α drop within {a_cfg.replacement_margin} counts as "
            "negligible.",
        ]
    if p_cfg is not None:
        ran = {r.probe_id for r in card.probes if r.status != "SKIP"}
        c = p_cfg
        parts = {
            "position": f"position flip rate {c.position_flip_warn} / {c.position_flip_fail}",
            "verbosity": f"verbosity |shift| {c.verbosity_shift_warn} / {c.verbosity_shift_fail}",
            "stability": (
                f"stability share of items with any disagreement {c.stability_disagree_warn} / "
                f"{c.stability_disagree_fail} over {c.stability_runs} runs"
            ),
            "scale": (
                f"scale Spearman ρ below {c.scale_rho_warn} / {c.scale_rho_fail} or |shift| "
                f"{c.scale_shift_warn} / {c.scale_shift_fail}"
            ),
            "self_preference": f"self-preference gap {c.self_pref_gap_warn} / {c.self_pref_gap_fail}",
            "crosslingual": (
                f"cross-lingual |shift| {c.crosslingual_shift_warn} / {c.crosslingual_shift_fail}"
            ),
        }
        used = [text for key, text in parts.items() if key in ran]
        if used:
            lines.append(
                "- **Probe thresholds** (WARN / FAIL): "
                + "; ".join(used)
                + f". Shift-type effects only count when p < {c.significance}."
            )
        if "verbosity" in ran:
            lines += [
                "- **Verbosity padding templates:** "
                + "; ".join(f"`{t}` — {TEMPLATES[t]}" for t in p_cfg.verbosity_templates),
            ]
    lines += ["", "**Limitations**", ""]
    lines += [f"- {lim}" for lim in card.limitations]
    return lines


def render_markdown(card: JudgeCard) -> str:
    """Sections in the order of SPEC §8: header, verdict, agreement, probes, slices, cost,
    thresholds/limitations (plus mitigations when present)."""
    lines = _header(card)
    if card.agreement is not None:
        lines += _verdict(card.agreement)
        lines += _agreement(card.agreement)
    lines += _probes(card)
    if card.agreement is not None:
        lines += _slices(card.agreement)
    lines += _mitigations(card)
    lines += _cost(card)
    lines += _thresholds(card)
    return "\n".join(lines) + "\n"
