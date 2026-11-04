"""The Judge Card: one page summarising how far a judge can be trusted."""

from __future__ import annotations

from datetime import date
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from judgecal import __version__
from judgecal.agreement.report import AgreementReport
from judgecal.config import ProbeConfig, TaskConfig
from judgecal.probes.base import ProbeResult
from judgecal.stats import Estimate

LIMITATIONS = (
    "Human labels are treated as ground truth; if the annotators share a bias, so will this "
    "assessment.",
    "Verbosity padding is assumed to be content-neutral (templates listed above); a judge may "
    "legitimately penalise some of it, which would read as a negative verbosity bias.",
    "Small samples give wide confidence intervals; read the CI, not just the point estimate. "
    "Probes run on a sample of items to control cost.",
    "Bootstrap CIs resample items and assume items are independent; repeated prompts or "
    "near-duplicates make the intervals too narrow.",
    "The cross-lingual probe (when run) relies on the supplied translations being faithful; a "
    "bad translation reads as judge inconsistency.",
    "The verdict covers this task, prompt and data distribution only; re-check after changing "
    "any of them.",
)


class JudgeInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    judge_id: str
    model: str | None = None
    prompt_hash: str | None = None
    provider: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class MitigationResult(BaseModel):
    """Before/after comparison for one mitigation (e.g. order swapping, majority vote)."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    metric: str
    before: Estimate
    after: Estimate
    extra_calls_per_item: float
    notes: str = ""


class ProbeRun(BaseModel):
    """Output of ``judgecal probe``: probe results plus the judge and config used."""

    model_config = ConfigDict(frozen=True)

    judge: JudgeInfo
    task: TaskConfig
    config: ProbeConfig
    results: tuple[ProbeResult, ...]
    mitigations: tuple[MitigationResult, ...] = ()


class JudgeCard(BaseModel):
    model_config = ConfigDict(frozen=True)

    tool_version: str = __version__
    created: str = Field(default_factory=lambda: date.today().isoformat())
    judge: JudgeInfo
    task: TaskConfig
    agreement: AgreementReport | None = None
    probe_run: ProbeRun | None = None
    mitigations: tuple[MitigationResult, ...] = ()
    limitations: tuple[str, ...] = LIMITATIONS

    @property
    def probes(self) -> tuple[ProbeResult, ...]:
        """Live probe results plus offline ones (from the agreement report) not run live."""
        live = self.probe_run.results if self.probe_run else ()
        seen = {r.probe_id for r in live}
        offline = self.agreement.offline_probes if self.agreement else ()
        return live + tuple(r for r in offline if r.probe_id not in seen)

    def to_markdown(self) -> str:
        from judgecal.card.markdown import render_markdown

        return render_markdown(self)

    def to_json(self) -> str:
        from judgecal.card.json import card_to_json

        return card_to_json(self)


def build_card(
    *,
    agreement: AgreementReport | None = None,
    probe_run: ProbeRun | None = None,
    judge: JudgeInfo | None = None,
    mitigations: tuple[MitigationResult, ...] = (),
    created: str | None = None,
) -> JudgeCard:
    """Assemble a card from an agreement report and/or a probe run."""
    if agreement is None and probe_run is None:
        raise ValueError("a Judge Card needs an agreement report, a probe run, or both")
    task = agreement.task if agreement is not None else probe_run.task  # type: ignore[union-attr]
    if judge is None:
        if probe_run is not None:
            judge = probe_run.judge
        else:
            assert agreement is not None
            judge = JudgeInfo(judge_id=agreement.judge_id)
    if not mitigations and probe_run is not None:
        mitigations = probe_run.mitigations
    kwargs: dict[str, Any] = {}
    if created is not None:
        kwargs["created"] = created
    return JudgeCard(
        judge=judge,
        task=task,
        agreement=agreement,
        probe_run=probe_run,
        mitigations=mitigations,
        **kwargs,
    )
