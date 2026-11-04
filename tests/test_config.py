from __future__ import annotations

import pytest
from pydantic import ValidationError

from judgecal.config import AgreementConfig, ProbeConfig, TaskConfig


def test_labels_are_canonical_strings(ordinal_task: TaskConfig) -> None:
    assert ordinal_task.labels == ("1", "2", "3", "4", "5")
    assert ordinal_task.canonicalize("3") == "3"
    assert ordinal_task.canonicalize(3) == "3"
    assert ordinal_task.canonicalize("3.0") == "3"
    assert ordinal_task.canonicalize(" 4 ") == "4"
    assert ordinal_task.canonicalize("6") is None
    assert ordinal_task.canonicalize("three") is None


def test_ordinal_keeps_declared_order_not_string_order() -> None:
    task = TaskConfig(label_type="ordinal", labels=[2, 10, 30])
    assert task.labels == ("2", "10", "30")
    assert task.index("10") == 1
    assert task.numeric_values() == (2.0, 10.0, 30.0)


def test_non_numeric_ordinal_uses_ranks() -> None:
    task = TaskConfig(label_type="ordinal", labels=["bad", "ok", "good"])
    assert not task.is_numeric
    assert task.numeric_values() == (0.0, 1.0, 2.0)
    assert task.canonicalize("GOOD") == "good"


def test_binary_positive_defaults_to_last() -> None:
    assert TaskConfig(label_type="binary", labels=["no", "yes"]).positive_label == "yes"
    with pytest.raises(ValidationError):
        TaskConfig(label_type="binary", labels=["no", "yes"], positive_label="maybe")
    with pytest.raises(ValidationError):
        TaskConfig(label_type="binary", labels=["a", "b", "c"])


def test_pairwise_defaults_and_validation() -> None:
    task = TaskConfig(label_type="pairwise")
    assert task.labels == ("A", "B", "tie")
    assert task.has_tie
    assert TaskConfig(label_type="pairwise", labels=["A", "B"]).has_tie is False
    with pytest.raises(ValidationError):
        TaskConfig(label_type="pairwise", labels=["left", "right"])


def test_invalid_label_sets() -> None:
    with pytest.raises(ValidationError):
        TaskConfig(label_type="ordinal", labels=[1])
    with pytest.raises(ValidationError):
        TaskConfig(label_type="ordinal", labels=[1, 1, 2])
    with pytest.raises(ValidationError):
        TaskConfig(label_type="ordinal", labels=[True, False])
    with pytest.raises(ValidationError):
        TaskConfig(label_type="categorical", labels=["a", "b"], positive_label="a")


def test_display_labels_must_be_permutation(ordinal_task: TaskConfig) -> None:
    rev = ordinal_task.with_display(tuple(reversed(ordinal_task.labels)))
    assert rev.shown_labels == ("5", "4", "3", "2", "1")
    assert rev.labels == ordinal_task.labels
    with pytest.raises(ValidationError):
        TaskConfig(label_type="ordinal", labels=[1, 2], display_labels=[1, 3])


def test_threshold_ordering_validated() -> None:
    with pytest.raises(ValidationError):
        AgreementConfig(unreliable_below=0.7, reliable_at=0.6)
    with pytest.raises(ValidationError):
        ProbeConfig(position_flip_warn=0.3, position_flip_fail=0.2)
    with pytest.raises(ValidationError):
        ProbeConfig(scale_rho_warn=0.5, scale_rho_fail=0.8)
