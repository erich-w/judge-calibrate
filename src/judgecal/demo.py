"""Offline demo: a simulated judge with injected biases on synthetic multi-annotator data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from judgecal.agreement import analyze_agreement
from judgecal.card.model import JudgeCard, JudgeInfo, MitigationResult, ProbeRun, build_card
from judgecal.config import AgreementConfig, ProbeConfig
from judgecal.io import write_human, write_items, write_judge
from judgecal.judges import SimulatedJudge, judge_items
from judgecal.mitigation import demo_mitigations
from judgecal.probes import DEFAULT_PROBES, run_probes
from judgecal.synthetic import make_synthetic_dataset

DemoTask = Literal["ordinal", "pairwise"]

BIASED: dict[DemoTask, dict[str, Any]] = {
    "ordinal": {
        "noise": 0.75,
        "leniency": 0.2,
        "verbosity_slope": 0.25,
        "instability": 0.12,
        "scale_bias": 0.4,
        "self_preference": 0.6,
        "family": "alpha",
        "language_bias": {"zh": -0.4},
    },
    "pairwise": {
        "noise": 0.2,
        "position_bias": 0.3,
        "verbosity_slope": 0.3,
        "instability": 0.08,
    },
}
JUDGE_FAMILY = "alpha"  # the simulated judge "belongs" to the alpha-* generators
CLEAN: dict[DemoTask, dict[str, Any]] = {"ordinal": {"noise": 0.6}, "pairwise": {"noise": 0.15}}


@dataclass(frozen=True)
class DemoOutput:
    card: JudgeCard
    markdown_path: Path
    json_path: Path
    inputs_dir: Path


def _task_toml(label_type: str, labels: tuple[str, ...], positive: str | None) -> str:
    quoted = ", ".join(f'"{x}"' if not x.lstrip("-").isdigit() else x for x in labels)
    out = f'label_type = "{label_type}"\nlabels = [{quoted}]\n'
    if positive is not None:
        out += f'positive_label = "{positive}"\n'
    out += f'\n[probes]\njudge_family = "{JUDGE_FAMILY}"\n'
    return out


def _judge_toml(params: dict[str, Any]) -> str:
    lines = ['provider = "simulated"', 'judge_id = "sim-judge"', "", "[simulated]"]
    lines += [f"{k} = {_toml_value(v)}" for k, v in params.items()]
    return "\n".join(lines) + "\n"


def _toml_value(v: Any) -> str:
    if isinstance(v, dict):
        return "{ " + ", ".join(f'"{k}" = {_toml_value(x)}' for k, x in v.items()) + " }"
    if isinstance(v, str):
        return f'"{v}"'
    return repr(v)


def run_demo(
    label_type: DemoTask = "ordinal",
    *,
    clean: bool = False,
    out_dir: str | Path = "judgecal_demo",
    n_items: int = 300,
    sample_size: int = 100,
    n_bootstrap: int = 2000,
    seed: int = 0,
    created: str | None = None,
) -> DemoOutput:
    """Generate data, judge it with a simulated judge, run every analysis and write the card."""
    out = Path(out_dir)
    ds = make_synthetic_dataset(label_type, n_items=n_items, seed=seed, translations=True)
    params = dict(CLEAN[label_type] if clean else BIASED[label_type])
    judge = SimulatedJudge.from_dataset(ds, judge_id="sim-judge", seed=seed, **params)
    items = list(ds.items.values())
    ds.judge = judge_items(judge, items, ds.task, runs=3)

    suffix = f"{label_type}{'_clean' if clean else ''}"
    inputs = out / "inputs" / suffix  # separate folders: --clean must not replace the biased inputs
    write_items(inputs / "items.jsonl", items)
    write_human(inputs / "human.csv", ds.human)
    write_judge(inputs / "judge.csv", ds.judge)
    (inputs / "task.toml").write_text(
        _task_toml(label_type, ds.task.labels, ds.task.positive_label), encoding="utf-8"
    )
    (inputs / "judge.toml").write_text(_judge_toml(params), encoding="utf-8")

    agree_cfg = AgreementConfig(n_bootstrap=n_bootstrap, seed=seed)
    probe_cfg = ProbeConfig(
        sample_size=sample_size, n_bootstrap=n_bootstrap, seed=seed, judge_family=JUDGE_FAMILY
    )
    # self-preference runs offline from the judge outputs, on all items
    agreement = analyze_agreement(ds, "sim-judge", agree_cfg, probe_cfg)
    results = run_probes(judge, items, ds.task, (*DEFAULT_PROBES, "crosslingual"), probe_cfg)
    info = JudgeInfo(
        judge_id="sim-judge",
        model="SimulatedJudge, " + ("unbiased" if clean else "injected biases"),
        provider="simulated",
        params=params,
    )
    probe_run = ProbeRun(judge=info, task=ds.task, config=probe_cfg, results=tuple(results))
    mitigations: tuple[MitigationResult, ...] = demo_mitigations(ds, judge, agree_cfg, probe_cfg)
    card = build_card(
        agreement=agreement,
        probe_run=probe_run,
        judge=info,
        mitigations=mitigations,
        created=created,
    )
    md_path = out / f"judge_card_{suffix}.md"
    json_path = out / f"judge_card_{suffix}.json"
    out.mkdir(parents=True, exist_ok=True)
    md_path.write_text(card.to_markdown(), encoding="utf-8")
    json_path.write_text(card.to_json(), encoding="utf-8")
    return DemoOutput(card=card, markdown_path=md_path, json_path=json_path, inputs_dir=inputs)
