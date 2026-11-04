"""Turn a Judge Card into a pass/fail gate for pytest or CI.

Example::

    from judgecal.card import load_card
    from judgecal.gates import assert_judge_reliable

    def test_judge_is_trustworthy():
        assert_judge_reliable(load_card("judge_card.json"), min_kappa=0.6, max_position_flip=0.1)
"""

from __future__ import annotations

from dataclasses import dataclass

from judgecal.card.model import JudgeCard
from judgecal.stats import Estimate


class JudgeNotReliableError(AssertionError):
    """Raised by :func:`assert_judge_reliable`; the message lists every failed check."""


@dataclass(frozen=True)
class GateCheck:
    name: str
    passed: bool
    detail: str


def _value(est: Estimate | None, use_ci: bool, worst_side: str) -> float | None:
    if est is None or est.value is None:
        return None
    if use_ci:
        bound = est.ci_low if worst_side == "low" else est.ci_high
        return bound if bound is not None else est.value
    return est.value


def check_judge(
    card: JudgeCard,
    *,
    min_kappa: float | None = 0.6,
    max_position_flip: float | None = 0.1,
    max_verbosity_shift: float | None = None,
    max_stability_disagreement: float | None = None,
    max_unparseable_rate: float | None = None,
    no_probe_fail: bool = False,
    use_ci: bool = False,
    strict: bool = False,
) -> list[GateCheck]:
    """Evaluate the gate. ``min_kappa`` applies to the card's headline agreement metric.

    ``use_ci`` compares the pessimistic CI bound instead of the point estimate. A check whose
    statistic is missing (probe not run, no agreement) passes unless ``strict``.
    """
    checks: list[GateCheck] = []

    def missing(name: str) -> None:
        checks.append(GateCheck(name, not strict, "not available on this card"))

    a = card.agreement
    if min_kappa is not None:
        v = _value(a.verdict.headline if a else None, use_ci, "low")
        if v is None:
            missing("min_kappa")
        else:
            name = a.verdict.headline_name if a else "agreement"
            checks.append(
                GateCheck("min_kappa", v >= min_kappa, f"{name} {v:.3f} (min {min_kappa})")
            )
    probes = {r.probe_id: r for r in card.probes if r.status != "SKIP"}
    for key, probe_id, limit, label in (
        ("max_position_flip", "position", max_position_flip, "flip rate"),
        ("max_verbosity_shift", "verbosity", max_verbosity_shift, "|verbosity shift|"),
        (
            "max_stability_disagreement",
            "stability",
            max_stability_disagreement,
            "items with run disagreement",
        ),
    ):
        if limit is None:
            continue
        r = probes.get(probe_id)
        if r is None or r.headline is None or r.headline.value is None:
            missing(key)
            continue
        if key == "max_verbosity_shift":
            est = r.headline
            if use_ci and est.ci_low is not None and est.ci_high is not None:
                v = max(abs(est.ci_low), abs(est.ci_high))
            else:
                v = abs(est.value or 0.0)
        else:
            v = _value(r.headline, use_ci, "high") or 0.0
        checks.append(GateCheck(key, v <= limit, f"{label} {v:.3f} (max {limit})"))
    if max_unparseable_rate is not None:
        if a is None or a.cost.n_calls == 0:
            missing("max_unparseable_rate")
        else:
            rate = a.cost.n_unparseable / a.cost.n_calls
            checks.append(
                GateCheck(
                    "max_unparseable_rate",
                    rate <= max_unparseable_rate,
                    f"unparseable {rate:.3f} (max {max_unparseable_rate})",
                )
            )
    if no_probe_fail:
        failed = [r.title for r in card.probes if r.status == "FAIL"]
        checks.append(
            GateCheck(
                "no_probe_fail",
                not failed,
                "FAIL: " + ", ".join(failed) if failed else "no probe failed",
            )
        )
    return checks


def assert_judge_reliable(card: JudgeCard, **thresholds: object) -> None:
    """Raise :class:`JudgeNotReliableError` listing every failed check (see :func:`check_judge`)."""
    checks = check_judge(card, **thresholds)  # type: ignore[arg-type]
    failed = [c for c in checks if not c.passed]
    if failed:
        lines = "\n".join(f"  - {c.name}: {c.detail}" for c in failed)
        raise JudgeNotReliableError(
            f"judge `{card.judge.judge_id}` failed {len(failed)} check(s):\n{lines}"
        )
