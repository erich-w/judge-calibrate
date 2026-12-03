"""Command-line interface (``judgecal``)."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from judgecal import __version__
from judgecal.errors import JudgeCalError

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="How much should you trust your LLM judge? Agreement vs the human ceiling, bias probes, Judge Card.",
)
console = Console()
err_console = Console(stderr=True)

OUT_DIR = Path("judgecal_out")
STATUS_STYLE = {"PASS": "green", "WARN": "yellow", "FAIL": "red", "SKIP": "dim"}
VERDICT_STYLE = {
    "RELIABLE": "bold green",
    "USE WITH CAUTION": "bold yellow",
    "UNRELIABLE": "bold red",
}


def _fail(message: str, code: int = 2) -> NoReturn:
    err_console.print(f"[bold red]error:[/] {message}")
    raise typer.Exit(code)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@app.command()
def version() -> None:
    """Print the installed version."""
    typer.echo(__version__)


@app.command()
def agree(
    human: Annotated[
        Path, typer.Option(help="Human labels: item_id, annotator_id, label (.csv/.jsonl).")
    ],
    judge: Annotated[
        Path, typer.Option(help="Judge outputs: item_id, judge_id, label[, run, ...].")
    ],
    task: Annotated[
        Path, typer.Option(help="task.toml (label_type, labels, optional [agreement]).")
    ],
    items: Annotated[
        Path | None, typer.Option(help="items.jsonl/.csv; enables slices by generator/meta.")
    ] = None,
    judge_id: Annotated[
        str | None, typer.Option(help="Which judge to analyse if the file has several.")
    ] = None,
    out: Annotated[Path, typer.Option(help="Where to write the agreement report (JSON).")] = OUT_DIR
    / "agreement.json",
    n_bootstrap: Annotated[
        int | None, typer.Option(help="Override the number of bootstrap resamples.")
    ] = None,
    judge_family: Annotated[
        str | None,
        typer.Option(
            help="Judge's model family (substring of `generator`): offline self-preference."
        ),
    ] = None,
) -> None:
    """Offline agreement analysis: judge vs humans, against the human ceiling."""
    from judgecal.agreement import analyze_agreement
    from judgecal.io import load_configs, load_dataset

    try:
        task_cfg, agree_cfg, probe_cfg = load_configs(task)
        if judge_family is not None:
            probe_cfg = probe_cfg.model_copy(update={"judge_family": judge_family})
        if n_bootstrap is not None:
            agree_cfg = agree_cfg.model_copy(update={"n_bootstrap": n_bootstrap})
        ds = load_dataset(task_cfg, human=human, judge=judge, items=items)
        with console.status("Computing agreement and bootstrap CIs..."):
            report = analyze_agreement(ds, judge_id, agree_cfg, probe_cfg)
    except JudgeCalError as exc:
        _fail(str(exc))
    _write(out, report.model_dump_json(indent=2))
    v = report.verdict
    console.print(
        f"Verdict: [{VERDICT_STYLE.get(v.label, 'bold')}]{v.label}[/]  {v.headline_name} = {v.headline.fmt()}"
    )
    console.print(v.reason)
    table = Table(title=f"Agreement — {report.judge_id} ({report.n_scored} items scored)")
    table.add_column("Metric")
    table.add_column("Value [95% CI]")
    from judgecal.agreement.report import METRIC_LABELS

    for key, est in report.metrics.items():
        table.add_row(METRIC_LABELS[key], est.fmt(signed=key == "mean_signed_error"))
    if report.ceiling is not None:
        table.add_row("Human ceiling (LOAO)", report.ceiling.loao_human.fmt())
        table.add_row("Judge vs same pool (LOAO)", report.ceiling.loao_judge.fmt())
        table.add_row("α drop, judge replaces a human", report.ceiling.alpha_drop.fmt(signed=True))
    console.print(table)
    for r in report.offline_probes:
        console.print(f"• [bold]{r.title}[/] [{STATUS_STYLE[r.status]}]{r.status}[/]: {r.summary}")
    console.print(f"Wrote [bold]{out}[/]")


@app.command()
def probe(
    items: Annotated[Path, typer.Option(help="items.jsonl/.csv to probe.")],
    task: Annotated[Path, typer.Option(help="task.toml (optional [probes] table for thresholds).")],
    judge_config: Annotated[Path, typer.Option(help="judge.toml (provider, model, prompt, ...).")],
    human: Annotated[
        Path | None, typer.Option(help="Human labels (needed for provider = simulated).")
    ] = None,
    probes: Annotated[
        str,
        typer.Option(
            help="Comma-separated: position, verbosity, stability, scale, crosslingual, "
            "self_preference."
        ),
    ] = "position,verbosity,stability,scale",
    mitigations: Annotated[
        str,
        typer.Option(
            help="Before/after on the probe sample: swap and/or majority (needs --human)."
        ),
    ] = "",
    sample: Annotated[
        int | None, typer.Option(help="Items per probe (default from config: 100).")
    ] = None,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip the cost confirmation.")] = False,
    out: Annotated[Path, typer.Option(help="Where to write the probe results (JSON).")] = OUT_DIR
    / "probes.json",
) -> None:
    """Run bias probes against a live judge (asks before spending money)."""
    from judgecal.card.model import JudgeInfo, ProbeRun
    from judgecal.data import Dataset
    from judgecal.io import load_configs, load_human, load_items
    from judgecal.judges import LLMJudge, SimulatedJudge, build_judge, load_judge_config
    from judgecal.mitigation import compare_mitigations
    from judgecal.probes import add_calls, estimate_cost, run_probes

    try:
        task_cfg, _, probe_cfg = load_configs(task)
        if sample is not None:
            probe_cfg = probe_cfg.model_copy(update={"sample_size": sample})
        item_map = load_items(items, task_cfg)
        ds = Dataset(task=task_cfg, items=item_map)
        if human is not None:
            ds.human = load_human(human, task_cfg, item_map)
        jcfg = load_judge_config(judge_config)
        judge = build_judge(jcfg, ds)
        names = [p.strip() for p in probes.split(",") if p.strip()]
        mit_names = [m.strip() for m in mitigations.split(",") if m.strip()]
        if set(mit_names) - {"swap", "majority"}:
            _fail("--mitigations accepts swap and/or majority")
        if (mit_names or "self_preference" in names) and human is None:
            _fail("self_preference and --mitigations need --human labels")
        est = estimate_cost(judge, list(item_map.values()), task_cfg, names, probe_cfg)
        if mit_names:
            n_sample = min(probe_cfg.sample_size, len(item_map))
            per_item = 1 + 2 * ("swap" in mit_names) + 5 * ("majority" in mit_names)
            est = add_calls(est, "mitigations", per_item * n_sample)
    except JudgeCalError as exc:
        _fail(str(exc))
    if isinstance(judge, SimulatedJudge):
        console.print(f"Simulated judge: {est.calls:,} calls, no API cost.")
    else:
        console.print(
            f"Estimated [bold]{est.calls:,}[/] judge calls (≈{est.tokens_in:,} input + ≤{est.tokens_out:,} "
            f"output tokens; cached calls are free; unparseable outputs are retried once). "
            f"Per probe: {est.per_probe}"
        )
        if not yes and not typer.confirm("Run the probes?", default=False):
            raise typer.Exit(1)
    try:
        with console.status("Running probes..."):
            human_map = ds.human_labels_per_item() if ds.human else None
            results = run_probes(
                judge, list(item_map.values()), task_cfg, names, probe_cfg, human=human_map
            )
            mits = (
                compare_mitigations(
                    judge,
                    list(item_map.values()),
                    task_cfg,
                    ds.human,
                    which=mit_names,
                    probe_config=probe_cfg,
                    measure_bias=False,
                )
                if mit_names
                else ()
            )
    except JudgeCalError as exc:
        _fail(str(exc))
    info = JudgeInfo(
        judge_id=judge.judge_id,
        model=judge.client.model if isinstance(judge, LLMJudge) else "SimulatedJudge",
        prompt_hash=judge.prompt_hash(task_cfg) if isinstance(judge, LLMJudge) else None,
        provider=jcfg.provider,
        params=judge.params
        if isinstance(judge, SimulatedJudge)
        else {"temperature": jcfg.temperature},
    )
    run = ProbeRun(
        judge=info, task=task_cfg, config=probe_cfg, results=tuple(results), mitigations=mits
    )
    _write(out, run.model_dump_json(indent=2))
    table = Table(title=f"Bias probes — {judge.judge_id}")
    for col in ("Probe", "Status", "Headline", "Value [95% CI]"):
        table.add_column(col)
    for r in results:
        table.add_row(
            r.title,
            f"[{STATUS_STYLE[r.status]}]{r.status}[/]",
            r.headline_name or "—",
            r.headline.fmt() if r.headline else "—",
        )
    console.print(table)
    for r in results:
        console.print(f"• [bold]{r.title}[/]: {r.summary}")
    for m in mits:
        console.print(f"• {m.name}: {m.metric} {m.before.fmt()} → {m.after.fmt()}")
    console.print(f"Wrote [bold]{out}[/]")


@app.command()
def card(
    agreement: Annotated[Path | None, typer.Option(help="Output of `judgecal agree`.")] = None,
    probes: Annotated[Path | None, typer.Option(help="Output of `judgecal probe`.")] = None,
    out: Annotated[Path, typer.Option(help="Markdown card path.")] = Path("judge_card.md"),
    json_out: Annotated[
        Path | None, typer.Option("--json", help="Also write the card as JSON.")
    ] = None,
) -> None:
    """Assemble the Judge Card from `agree` and/or `probe` results."""
    from judgecal.agreement.report import AgreementReport
    from judgecal.card import ProbeRun, build_card

    default_a, default_p = OUT_DIR / "agreement.json", OUT_DIR / "probes.json"
    if agreement is None and default_a.exists():
        agreement = default_a
    if probes is None and default_p.exists():
        probes = default_p
    if agreement is None and probes is None:
        _fail(
            "nothing to put on the card: run `judgecal agree` and/or `judgecal probe` first, "
            "or pass --agreement / --probes"
        )
    try:
        report = (
            AgreementReport.model_validate_json(agreement.read_text(encoding="utf-8"))
            if agreement
            else None
        )
        run = ProbeRun.model_validate_json(probes.read_text(encoding="utf-8")) if probes else None
    except (OSError, ValueError) as exc:
        _fail(f"could not read results: {exc}")
    judge_card = build_card(agreement=report, probe_run=run)
    _write(out, judge_card.to_markdown())
    console.print(f"Wrote [bold]{out}[/]")
    if json_out is not None:
        _write(json_out, judge_card.to_json())
        console.print(f"Wrote [bold]{json_out}[/]")


@app.command()
def demo(
    clean: Annotated[
        bool, typer.Option("--clean", help="Unbiased simulated judge (probes should mostly PASS).")
    ] = False,
    task: Annotated[str, typer.Option(help="ordinal, pairwise or all.")] = "all",
    out_dir: Annotated[Path, typer.Option(help="Where to write cards and example inputs.")] = Path(
        "judgecal_demo"
    ),
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Do not print the card.")] = False,
) -> None:
    """Simulated judge with injected biases -> full Judge Card, offline, no API key."""
    from judgecal.demo import run_demo

    if task not in {"ordinal", "pairwise", "all"}:
        _fail("--task must be ordinal, pairwise or all")
    tasks = ["ordinal", "pairwise"] if task == "all" else [task]
    outputs = []
    for t in tasks:
        with console.status(
            f"Demo: {t} task ({'unbiased' if clean else 'biased'} simulated judge)..."
        ):
            outputs.append(run_demo(t, clean=clean, out_dir=out_dir))  # type: ignore[arg-type]
    if not quiet:
        console.print(Markdown(outputs[0].card.to_markdown()))
    for o in outputs:
        v = o.card.agreement.verdict if o.card.agreement else None
        verdict = f" — verdict [{VERDICT_STYLE.get(v.label, 'bold')}]{v.label}[/]" if v else ""
        statuses = ", ".join(f"{r.probe_id} {r.status}" for r in o.card.probes)
        console.print(f"[bold]{o.markdown_path}[/]{verdict}; probes: {statuses}")
    console.print(f"Example inputs to re-run the CLI on: [bold]{outputs[0].inputs_dir.parent}[/]")


@app.command()
def check(
    card_json: Annotated[
        Path, typer.Argument(help="Judge Card JSON (from `card --json` or `demo`).")
    ],
    min_kappa: Annotated[float | None, typer.Option(help="Minimum headline agreement.")] = 0.6,
    max_position_flip: Annotated[
        float | None, typer.Option(help="Maximum position flip rate.")
    ] = 0.1,
    max_verbosity_shift: Annotated[
        float | None, typer.Option(help="Maximum |verbosity shift|.")
    ] = None,
    max_stability_disagreement: Annotated[
        float | None, typer.Option(help="Maximum share of items whose runs disagree.")
    ] = None,
    no_probe_fail: Annotated[bool, typer.Option(help="Fail if any probe is FAIL.")] = False,
    use_ci: Annotated[bool, typer.Option(help="Compare the pessimistic CI bound.")] = False,
    strict: Annotated[bool, typer.Option(help="Missing statistics count as failures.")] = False,
) -> None:
    """CI gate: exit 1 if the card does not meet the thresholds."""
    from judgecal.card import load_card
    from judgecal.gates import check_judge

    try:
        judge_card = load_card(card_json)
    except (OSError, ValueError) as exc:
        _fail(f"could not read card: {exc}")
    checks = check_judge(
        judge_card,
        min_kappa=min_kappa,
        max_position_flip=max_position_flip,
        max_verbosity_shift=max_verbosity_shift,
        max_stability_disagreement=max_stability_disagreement,
        no_probe_fail=no_probe_fail,
        use_ci=use_ci,
        strict=strict,
    )
    for c in checks:
        mark = "[green]PASS[/]" if c.passed else "[red]FAIL[/]"
        console.print(f"{mark} {c.name}: {c.detail}")
    if not all(c.passed for c in checks):
        raise typer.Exit(1)


def main() -> None:
    """Console-script entry point.

    Output redirected on Windows uses a legacy code page that cannot encode every character the
    CLI prints (the progress spinner, arrows, kappa and alpha), so unencodable characters are
    escaped instead of crashing the run.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="backslashreplace")
    app()
