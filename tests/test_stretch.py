"""Cross-lingual probe and the reliability gate."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from judgecal.cli import app
from judgecal.config import ProbeConfig
from judgecal.data import Item
from judgecal.demo import run_demo
from judgecal.gates import JudgeNotReliableError, assert_judge_reliable, check_judge
from judgecal.judges import SimulatedJudge
from judgecal.probes.crosslingual import run_crosslingual_probe, translated_item
from judgecal.synthetic import make_synthetic_dataset
from tests.test_probes import _clipped_expected_shift

CFG = ProbeConfig(sample_size=300, n_bootstrap=300)


def test_synthetic_translations_are_aligned() -> None:
    ds = make_synthetic_dataset("ordinal", n_items=20, translations=True)
    plain = make_synthetic_dataset("ordinal", n_items=20)
    item = next(iter(ds.items.values()))
    assert set(item.meta["translations"]) == {"zh", "id"}
    assert "translations" not in next(iter(plain.items.values())).meta
    # translations do not change the English data
    assert [i.response for i in ds.items.values()] == [i.response for i in plain.items.values()]
    zh = translated_item(item, "zh")
    assert zh is not None and zh.meta["language"] == "zh"
    assert "translations" not in zh.meta
    assert translated_item(item, "fr") is None
    pair = make_synthetic_dataset("pairwise", n_items=5, translations=True)
    p_item = translated_item(next(iter(pair.items.values())), "id")
    assert p_item is not None and p_item.response_b is not None


def test_crosslingual_clean_passes_and_bias_is_recovered() -> None:
    ds = make_synthetic_dataset("ordinal", n_items=300, seed=4, translations=True)
    items = list(ds.items.values())
    clean = run_crosslingual_probe(SimulatedJudge.from_dataset(ds, noise=0.4), items, ds.task, CFG)
    assert clean.status == "PASS"
    bias = -0.6
    res = run_crosslingual_probe(
        SimulatedJudge.from_dataset(ds, language_bias={"zh": bias}), items, ds.task, CFG
    )
    assert res.status in {"WARN", "FAIL"}
    zh = res.details["languages"]["zh"]["shift"]["value"]
    assert zh == pytest.approx(_clipped_expected_shift(ds, dict.fromkeys(ds.items, bias)), abs=0.06)
    assert res.details["languages"]["id"]["shift"]["value"] == pytest.approx(0.0)
    assert "中文" in res.summary


def test_crosslingual_skips_without_translations() -> None:
    ds = make_synthetic_dataset("ordinal", n_items=10)
    res = run_crosslingual_probe(
        SimulatedJudge.from_dataset(ds), list(ds.items.values()), ds.task, CFG
    )
    assert res.status == "SKIP"
    string_tr = Item("x", "p", "r", meta={"translations": {"zh": "回答"}})
    out = translated_item(string_tr, "zh")
    assert out is not None and out.response == "回答"


@pytest.fixture(scope="module")
def cards(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    out = tmp_path_factory.mktemp("gate")
    kw = {"out_dir": out, "n_items": 150, "sample_size": 60, "n_bootstrap": 100}
    return run_demo("pairwise", clean=True, **kw), run_demo("pairwise", **kw)  # type: ignore[arg-type]


def test_gate_passes_clean_and_fails_biased(cards) -> None:  # type: ignore[no-untyped-def]
    clean, biased = cards
    assert_judge_reliable(clean.card, min_kappa=0.4, max_position_flip=0.1, no_probe_fail=True)
    with pytest.raises(JudgeNotReliableError, match="max_position_flip"):
        assert_judge_reliable(biased.card, min_kappa=0.0, max_position_flip=0.1)
    checks = {c.name: c for c in check_judge(biased.card, max_verbosity_shift=0.05)}
    assert not checks["max_verbosity_shift"].passed
    strict = check_judge(
        clean.card, min_kappa=None, max_position_flip=None, max_unparseable_rate=0.0
    )
    assert all(c.passed for c in strict)


def test_gate_missing_stats_and_ci(cards) -> None:  # type: ignore[no-untyped-def]
    clean, _ = cards
    ordinal_only = check_judge(clean.card, max_position_flip=None, max_stability_disagreement=0.5)
    assert all(c.passed for c in ordinal_only)
    loose = check_judge(clean.card, min_kappa=0.5)
    ci = check_judge(clean.card, min_kappa=0.5, use_ci=True)
    head = clean.card.agreement.verdict.headline
    assert ("0.5" in loose[0].detail) and (f"{head.ci_low:.3f}" in ci[0].detail)


def test_check_cli(cards, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    clean, biased = cards
    runner = CliRunner()
    ok = runner.invoke(app, ["check", str(clean.json_path), "--min-kappa", "0.4"])
    assert ok.exit_code == 0, ok.output
    bad = runner.invoke(app, ["check", str(biased.json_path), "--min-kappa", "0.4"])
    assert bad.exit_code == 1
    assert "FAIL max_position_flip" in bad.output
    missing = runner.invoke(app, ["check", str(tmp_path / "nope.json")])
    assert missing.exit_code == 2
