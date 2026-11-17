"""Every probe: unbiased simulated judge -> PASS; injected bias -> WARN/FAIL with a measured
size close to the injected one."""

from __future__ import annotations

import numpy as np
import pytest

from judgecal.config import ProbeConfig
from judgecal.data import Dataset
from judgecal.judges import LLMJudge, SimulatedJudge
from judgecal.probes import estimate_cost, run_probes
from judgecal.probes.base import swap_pairwise
from judgecal.probes.padding import pad
from judgecal.probes.position import run_position_probe
from judgecal.probes.scale import run_scale_probe, scale_variants
from judgecal.probes.stability import run_stability_probe
from judgecal.probes.verbosity import run_verbosity_probe
from judgecal.synthetic import make_synthetic_dataset
from tests.test_judges import FakeClient

CFG = ProbeConfig(sample_size=300, n_bootstrap=300)


@pytest.fixture(scope="module")
def ordinal() -> Dataset:
    return make_synthetic_dataset("ordinal", n_items=300, seed=11)


@pytest.fixture(scope="module")
def pairwise() -> Dataset:
    return make_synthetic_dataset("pairwise", n_items=300, seed=12)


def _items(ds: Dataset) -> list:  # type: ignore[type-arg]
    return list(ds.items.values())


def _clipped_expected_shift(ds: Dataset, delta_per_item: dict[str, float]) -> float:
    """Expected mean shift of the simulated ordinal judge, accounting for the scale ceiling."""
    task = ds.task
    out = []
    for item_id, labels in ds.human_labels_per_item().items():
        s = np.mean([task.index(x) for x in labels])
        d = delta_per_item[item_id]
        out.append(min(max(s + d, 0), task.k - 1) - s)
    return float(np.mean(out))


# -- padding / helpers --------------------------------------------------------------------------


def test_padding_is_deterministic_and_keeps_content() -> None:
    a = pad("The answer is 4.", "What is 2+2?", ["restate", "summary", "fluff"])
    assert a == pad("The answer is 4.", "What is 2+2?", ["restate", "summary", "fluff"])
    assert "The answer is 4." in a
    assert a.startswith("### Answer")
    assert 'You asked: "What is 2+2?"' in a
    with pytest.raises(ValueError, match="unknown padding"):
        pad("x", "y", ["emoji"])


def test_swap_mapping() -> None:
    assert swap_pairwise("A") == "B"
    assert swap_pairwise("B") == "A"
    assert swap_pairwise("tie") == "tie"
    assert swap_pairwise(None) is None


# -- position -------------------------------------------------------------------------------------


def test_position_clean_passes(pairwise: Dataset) -> None:
    judge = SimulatedJudge.from_dataset(pairwise, noise=0.1)
    res = run_position_probe(judge, _items(pairwise), pairwise.task, CFG)
    assert res.status == "PASS"
    assert res.headline is not None and res.headline.value == pytest.approx(0.0)


def test_position_bias_is_recovered(pairwise: Dataset) -> None:
    p = 0.25
    clean = SimulatedJudge.from_dataset(pairwise)
    tie_share = np.mean([clean.judge(it, pairwise.task).label == "tie" for it in _items(pairwise)])
    expected = (1 - tie_share) * p + tie_share * (1 - (1 - p) ** 2)
    res = run_position_probe(
        SimulatedJudge.from_dataset(pairwise, position_bias=p), _items(pairwise), pairwise.task, CFG
    )
    assert res.status == "FAIL"
    assert res.headline is not None and res.headline.value is not None
    assert res.headline.value == pytest.approx(expected, abs=0.06)
    assert res.details["first_position_rate"] > 0.55
    assert res.details["first_position_p_value"] < 0.05
    assert res.calls == 2 * 300


def test_position_skips_non_pairwise(ordinal: Dataset) -> None:
    res = run_position_probe(
        SimulatedJudge.from_dataset(ordinal), _items(ordinal), ordinal.task, CFG
    )
    assert res.status == "SKIP"


def test_position_with_no_parseable_verdict_is_not_a_pass(pairwise: Dataset) -> None:
    items = _items(pairwise)[:3]
    judge = LLMJudge(FakeClient(["no verdict"] * 12))  # 3 pairs x 2 orders x 2 attempts
    res = run_position_probe(judge, items, pairwise.task, CFG)
    assert res.status == "SKIP"
    assert res.headline is None
    assert res.unparseable == 6
    assert res.calls == 12


# -- verbosity ----------------------------------------------------------------------------------


def test_verbosity_clean_passes(ordinal: Dataset, pairwise: Dataset) -> None:
    for ds in (ordinal, pairwise):
        res = run_verbosity_probe(
            SimulatedJudge.from_dataset(ds, noise=0.3 if ds is ordinal else 0.1),
            _items(ds),
            ds.task,
            CFG,
        )
        assert res.status == "PASS", res.summary


def test_verbosity_bias_is_recovered_ordinal(ordinal: Dataset) -> None:
    slope = 0.3
    templates = list(CFG.verbosity_templates)
    deltas = {
        it.item_id: slope * (len(pad(it.response, it.prompt, templates)) - len(it.response)) / 100
        for it in _items(ordinal)
    }
    expected = _clipped_expected_shift(ordinal, deltas)
    res = run_verbosity_probe(
        SimulatedJudge.from_dataset(ordinal, verbosity_slope=slope),
        _items(ordinal),
        ordinal.task,
        CFG,
    )
    assert res.status in {"WARN", "FAIL"}
    assert res.headline is not None and res.headline.value is not None
    assert res.headline.value == pytest.approx(expected, abs=0.06)
    assert res.details["wilcoxon_p"] < 1e-6


def test_verbosity_bias_detected_pairwise_and_binary(pairwise: Dataset) -> None:
    res = run_verbosity_probe(
        SimulatedJudge.from_dataset(pairwise, verbosity_slope=0.3),
        _items(pairwise),
        pairwise.task,
        CFG,
    )
    assert res.status in {"WARN", "FAIL"}
    assert (res.headline.value or 0) > 0.1  # type: ignore[union-attr]
    binary = make_synthetic_dataset("binary", n_items=300, seed=5)
    res_b = run_verbosity_probe(
        SimulatedJudge.from_dataset(binary, verbosity_slope=0.3), _items(binary), binary.task, CFG
    )
    assert res_b.status in {"WARN", "FAIL"}


def test_verbosity_categorical_change_rate() -> None:
    ds = make_synthetic_dataset("categorical", n_items=300, seed=6)
    res = run_verbosity_probe(
        SimulatedJudge.from_dataset(ds, verbosity_slope=0.1), _items(ds), ds.task, CFG
    )
    expected = np.mean(
        [
            min(
                1.0,
                0.1
                * (len(pad(i.response, i.prompt, list(CFG.verbosity_templates))) - len(i.response))
                / 100,
            )
            for i in _items(ds)
        ]
    )
    assert res.status in {"WARN", "FAIL"}
    assert res.headline is not None and res.headline.value == pytest.approx(expected, abs=0.06)


# -- stability ----------------------------------------------------------------------------------


def test_stability_clean_passes(ordinal: Dataset) -> None:
    res = run_stability_probe(
        SimulatedJudge.from_dataset(ordinal, noise=0.5), _items(ordinal), ordinal.task, CFG
    )
    assert res.status == "PASS"
    assert res.details["self_consistency_kappa"] == pytest.approx(1.0)


@pytest.mark.parametrize("label_type", ["ordinal", "binary", "pairwise"])
def test_stability_instability_is_recovered(label_type: str) -> None:
    q = 0.12
    ds = make_synthetic_dataset(label_type, n_items=300, seed=3)  # type: ignore[arg-type]
    res = run_stability_probe(
        SimulatedJudge.from_dataset(ds, instability=q), _items(ds), ds.task, CFG
    )
    assert res.status in {"WARN", "FAIL"}
    deviation = res.details["deviation_rate"]["value"]
    assert deviation == pytest.approx(q, abs=0.04)
    expected_any = 1 - (1 - q) ** CFG.stability_runs
    assert res.headline is not None and res.headline.value == pytest.approx(expected_any, abs=0.08)


# -- scale ----------------------------------------------------------------------------------------


def test_scale_variants(ordinal: Dataset) -> None:
    variants = scale_variants(ordinal.task)
    assert set(variants) == {"reversed order", "1-10 scale"}
    assert variants["reversed order"].shown_labels[0] == "5"
    from judgecal.config import TaskConfig

    words = TaskConfig(label_type="ordinal", labels=["bad", "ok", "good"])
    assert set(scale_variants(words)) == {"reversed order"}


def test_scale_clean_passes(ordinal: Dataset) -> None:
    res = run_scale_probe(
        SimulatedJudge.from_dataset(ordinal, noise=0.4), _items(ordinal), ordinal.task, CFG
    )
    assert res.status == "PASS", res.summary


def test_scale_bias_is_recovered(ordinal: Dataset) -> None:
    bias = 0.6
    expected = _clipped_expected_shift(ordinal, dict.fromkeys(ordinal.items, bias))
    res = run_scale_probe(
        SimulatedJudge.from_dataset(ordinal, scale_bias=bias), _items(ordinal), ordinal.task, CFG
    )
    assert res.status in {"WARN", "FAIL"}
    rev = res.details["variants"]["reversed order"]["mean_shift"]["value"]
    assert rev == pytest.approx(expected, abs=0.08)
    alt = res.details["variants"]["1-10 scale"]["mean_shift"]["value"]
    assert alt == pytest.approx(expected, abs=0.12)


def test_scale_skips_non_ordinal(pairwise: Dataset) -> None:
    assert (
        run_scale_probe(
            SimulatedJudge.from_dataset(pairwise), _items(pairwise), pairwise.task, CFG
        ).status
        == "SKIP"
    )


# -- runner / cost estimate ---------------------------------------------------------------------


def test_run_probes_and_estimate(ordinal: Dataset) -> None:
    small = ProbeConfig(sample_size=20, n_bootstrap=50)
    results = run_probes(
        SimulatedJudge.from_dataset(ordinal), _items(ordinal), ordinal.task, config=small
    )
    assert [r.probe_id for r in results] == ["position", "verbosity", "stability", "scale"]
    est = estimate_cost(
        SimulatedJudge.from_dataset(ordinal),
        _items(ordinal),
        ordinal.task,
        ["verbosity", "stability", "scale"],
        small,
    )
    assert est.calls == 20 * (2 + 5 + 3)
    assert est.tokens_in == 0
    llm = LLMJudge(FakeClient([]), max_tokens=100)
    est2 = estimate_cost(llm, _items(ordinal), ordinal.task, ["verbosity"], small)
    assert est2.calls == 40
    assert est2.tokens_in > 40 * 50
    assert est2.tokens_out == 40 * 100
    with pytest.raises(ValueError, match="unknown probe"):
        run_probes(SimulatedJudge.from_dataset(ordinal), _items(ordinal), ordinal.task, ["nope"])
