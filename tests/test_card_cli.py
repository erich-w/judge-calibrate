from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from judgecal.card import build_card, load_card
from judgecal.cli import app
from judgecal.demo import run_demo

runner = CliRunner()


@pytest.fixture(scope="module")
def biased_demo(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    out = tmp_path_factory.mktemp("demo")
    return run_demo(
        "ordinal", out_dir=out, n_items=150, sample_size=60, n_bootstrap=100, created="2026-01-01"
    )


def test_demo_card_sections_and_json_roundtrip(biased_demo) -> None:  # type: ignore[no-untyped-def]
    md = biased_demo.markdown_path.read_text(encoding="utf-8")
    for heading in (
        "# Judge Card",
        "## Verdict:",
        "## Agreement with humans",
        "### Human ceiling",
        "### Confusion matrix",
        "## Bias probes",
        "## Where the judge is worst",
        "## Cost and latency",
        "## Thresholds, templates and limitations",
    ):
        assert heading in md, heading
    assert md.index("## Verdict") < md.index("## Agreement") < md.index("## Bias probes")
    assert "restate" in md  # padding templates are listed
    assert "Human labels are treated as ground truth" in md
    loaded = load_card(biased_demo.json_path)
    assert loaded == biased_demo.card
    assert loaded.to_markdown() == md
    statuses = {r.probe_id: r.status for r in biased_demo.card.probes}
    assert statuses["position"] == "SKIP"
    assert statuses["verbosity"] in {"WARN", "FAIL"}
    assert statuses["stability"] in {"WARN", "FAIL"}


def test_clean_demo_mostly_passes(tmp_path: Path) -> None:
    for task in ("ordinal", "pairwise"):
        out = run_demo(
            task, clean=True, out_dir=tmp_path, n_items=150, sample_size=60, n_bootstrap=100
        )  # type: ignore[arg-type]
        statuses = [r.status for r in out.card.probes]
        assert set(statuses) <= {"PASS", "SKIP"}, statuses


def test_clean_demo_keeps_biased_inputs(tmp_path: Path) -> None:
    kw = {"out_dir": tmp_path, "n_items": 30, "sample_size": 10, "n_bootstrap": 10}
    biased = run_demo("ordinal", **kw)  # type: ignore[arg-type]
    before = (biased.inputs_dir / "judge.toml").read_text(encoding="utf-8")
    clean = run_demo("ordinal", clean=True, **kw)  # type: ignore[arg-type]
    assert clean.inputs_dir != biased.inputs_dir
    assert (biased.inputs_dir / "judge.toml").read_text(encoding="utf-8") == before


def test_pairwise_demo_flags_position(tmp_path: Path) -> None:
    out = run_demo("pairwise", out_dir=tmp_path, n_items=150, sample_size=60, n_bootstrap=100)
    statuses = {r.probe_id: r.status for r in out.card.probes}
    assert statuses["position"] == "FAIL"
    assert "Precision" in out.markdown_path.read_text(encoding="utf-8")


def test_build_card_requires_something() -> None:
    with pytest.raises(ValueError, match="needs"):
        build_card()


def test_cli_agree_probe_card_end_to_end(biased_demo, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    inputs = biased_demo.inputs_dir
    agreement = tmp_path / "agreement.json"
    res = runner.invoke(
        app,
        [
            "agree", "--items", str(inputs / "items.jsonl"), "--human", str(inputs / "human.csv"),
            "--judge", str(inputs / "judge.csv"), "--task", str(inputs / "task.toml"),
            "--out", str(agreement), "--n-bootstrap", "50",
        ],
    )  # fmt: skip
    assert res.exit_code == 0, res.output
    assert "Verdict:" in res.output
    assert json.loads(agreement.read_text())["judge_id"] == "sim-judge"

    probes = tmp_path / "probes.json"
    res = runner.invoke(
        app,
        [
            "probe", "--items", str(inputs / "items.jsonl"), "--task", str(inputs / "task.toml"),
            "--judge-config", str(inputs / "judge.toml"), "--human", str(inputs / "human.csv"),
            "--probes", "verbosity,stability", "--sample", "30", "--out", str(probes),
        ],
    )  # fmt: skip
    assert res.exit_code == 0, res.output
    assert "no API cost" in res.output

    md, js = tmp_path / "card.md", tmp_path / "card.json"
    res = runner.invoke(
        app,
        [
            "card",
            "--agreement",
            str(agreement),
            "--probes",
            str(probes),
            "--out",
            str(md),
            "--json",
            str(js),
        ],
    )
    assert res.exit_code == 0, res.output
    text = md.read_text(encoding="utf-8")
    assert "Verbosity bias" in text
    assert "## Verdict" in text
    assert load_card(js).judge.judge_id == "sim-judge"


def test_cli_errors_are_friendly(tmp_path: Path) -> None:
    task = tmp_path / "task.toml"
    task.write_text('label_type = "ordinal"\nlabels = [1, 2, 3]\n')
    human = tmp_path / "human.csv"
    human.write_text("item_id,annotator_id,label\nx,h1,9\n")
    judge = tmp_path / "judge.csv"
    judge.write_text("item_id,judge_id,label\nx,j,1\n")
    res = runner.invoke(
        app, ["agree", "--human", str(human), "--judge", str(judge), "--task", str(task)]
    )
    assert res.exit_code == 2
    assert "human.csv:2" in res.output
    res = runner.invoke(app, ["card", "--out", str(tmp_path / "c.md")], catch_exceptions=False)
    assert res.exit_code in (0, 2)


def test_cli_probe_asks_before_live_calls(tmp_path: Path, biased_demo) -> None:  # type: ignore[no-untyped-def]
    inputs = biased_demo.inputs_dir
    cfg = tmp_path / "judge.toml"
    cfg.write_text('provider = "openai"\nmodel = "m"\nbase_url = "http://127.0.0.1:9/v1"\n')
    res = runner.invoke(
        app,
        [
            "probe", "--items", str(inputs / "items.jsonl"), "--task", str(inputs / "task.toml"),
            "--judge-config", str(cfg), "--probes", "verbosity", "--sample", "5",
        ],
        input="n\n",
    )  # fmt: skip
    assert res.exit_code == 1
    assert "Estimated" in res.output
    assert "10 judge calls" in res.output


def test_cli_demo_and_version(tmp_path: Path) -> None:
    res = runner.invoke(app, ["version"])
    assert res.exit_code == 0
    res = runner.invoke(app, ["demo", "--task", "bogus"])
    assert res.exit_code == 2


@pytest.mark.parametrize("encoding", ["cp1252", "ascii"])
def test_demo_survives_limited_output_encodings(tmp_path: Path, encoding: str) -> None:
    # A subprocess gives the CLI a real, strict output stream, like a redirect on Windows does;
    # FORCE_COLOR makes rich treat it as a terminal, so the progress spinner is drawn as well.
    result = subprocess.run(
        [sys.executable, "-c", "from judgecal.cli import main; main()", "demo", "--quiet"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONIOENCODING": encoding, "FORCE_COLOR": "1"},
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode(encoding, "replace")
    assert len(list((tmp_path / "judgecal_demo").glob("judge_card_*.md"))) == 2
