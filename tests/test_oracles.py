"""Randomised property tests: own kappa / weighted kappa / alpha vs scikit-learn and krippendorff."""

from __future__ import annotations

import math
import warnings

import krippendorff
import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

from judgecal.agreement.alpha import krippendorff_alpha, krippendorff_alpha_labels
from judgecal.agreement.kappa import cohen_kappa, confusion_counts, kappa_from_confusion


@pytest.mark.parametrize("weights", [None, "linear", "quadratic"])
def test_kappa_matches_sklearn(weights: str | None) -> None:
    rng = np.random.default_rng(42)
    checked = 0
    for _ in range(400):
        k = int(rng.integers(2, 8))
        n = int(rng.integers(3, 120))
        a = rng.integers(0, k, n)
        agree = rng.random()
        b = np.where(rng.random(n) < agree, a, rng.integers(0, k, n))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = cohen_kappa_score(a, b, labels=list(range(k)), weights=weights)
        ours = kappa_from_confusion(confusion_counts(a, b, k), weights, warn=False)  # type: ignore[arg-type]
        if math.isnan(ref):
            assert math.isnan(ours)
            continue
        assert ours == pytest.approx(ref, abs=1e-10)
        checked += 1
    assert checked > 350


def test_string_api_uses_declared_order_not_string_order() -> None:
    labels = ["2", "10", "30"]  # numeric order; string sort would be 10 < 2 < 30
    a = ["2", "2", "10", "30", "30", "10", "2", "10"]
    b = ["30", "2", "10", "30", "2", "10", "2", "30"]
    idx = {lbl: i for i, lbl in enumerate(labels)}
    ref = cohen_kappa_score([idx[x] for x in a], [idx[x] for x in b], weights="quadratic")
    assert cohen_kappa(a, b, labels, "quadratic") == pytest.approx(ref)
    wrong_order = sorted(labels)
    assert cohen_kappa(a, b, wrong_order, "quadratic") != pytest.approx(ref)


def test_kappa_degenerate_returns_nan_with_warning() -> None:
    from judgecal.errors import JudgeCalWarning

    with pytest.warns(JudgeCalWarning, match="undefined"):
        value = cohen_kappa(["x", "x", "x"], ["x", "x", "x"], ["x", "y"])
    assert math.isnan(value)
    assert math.isnan(kappa_from_confusion(np.zeros((2, 2))))


@pytest.mark.parametrize("level", ["nominal", "ordinal", "interval"])
def test_alpha_matches_krippendorff(level: str) -> None:
    rng = np.random.default_rng(7)
    checked = 0
    for _ in range(300):
        k = int(rng.integers(2, 7))
        raters = int(rng.integers(2, 7))
        units = int(rng.integers(3, 50))
        truth = rng.integers(0, k, units)
        agree = rng.random()
        data = np.where(
            rng.random((raters, units)) < agree, truth, rng.integers(0, k, (raters, units))
        )
        data = data.astype(np.float64)
        data[rng.random((raters, units)) < rng.uniform(0, 0.4)] = np.nan
        idx = np.where(np.isnan(data), -1, data).astype(np.int64)
        ours = krippendorff_alpha(idx, k, level)  # type: ignore[arg-type]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ref = krippendorff.alpha(
                    reliability_data=data, level_of_measurement=level, value_domain=list(range(k))
                )
        except ValueError:  # the oracle refuses data with fewer than two distinct values
            continue
        if not np.isfinite(ref):
            assert not np.isfinite(ours)
            continue
        assert ours == pytest.approx(ref, abs=1e-10)
        checked += 1
    assert checked > 200


def test_alpha_ordinal_differs_from_interval_for_uneven_marginals() -> None:
    data = [[0, 1, 2, 3, 3, 3, -1], [0, 2, 2, 3, 3, 2, 1], [1, 1, 2, 3, -1, 3, 1]]
    assert krippendorff_alpha(data, 4, "ordinal") != pytest.approx(
        krippendorff_alpha(data, 4, "interval")
    )


def test_alpha_string_api_and_perfect_agreement() -> None:
    data = [["a", "b", None, "a"], ["a", "b", "b", "a"], [None, "b", "b", "a"]]
    assert krippendorff_alpha_labels(data, ["a", "b"]) == pytest.approx(1.0)
    assert math.isnan(krippendorff_alpha([[0, 0], [0, 0]], 2))  # no variation
    assert math.isnan(krippendorff_alpha([[0, -1], [-1, 1]], 2))  # nothing pairable
