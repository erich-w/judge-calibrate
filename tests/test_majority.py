from __future__ import annotations

from judgecal.config import TaskConfig
from judgecal.data import Dataset, HumanLabel, JudgeRecord
from judgecal.majority import majority_index, majority_label


def test_clear_majority(ordinal_task: TaskConfig) -> None:
    assert majority_label(["3", "3", "4"], ordinal_task) == ("3", False)


def test_nominal_tie_uses_label_order() -> None:
    task = TaskConfig(label_type="categorical", labels=["c", "a", "b"])
    assert majority_label(["a", "b"], task) == ("a", True)
    assert majority_label(["b", "c"], task) == ("c", True)


def test_ordinal_tie_uses_lower_median(ordinal_task: TaskConfig) -> None:
    assert majority_label(["5", "1"], ordinal_task) == ("1", True)
    assert majority_label(["1", "3", "5"], ordinal_task) == ("3", True)
    assert majority_label(["2", "2", "4", "4", "5", "5"], ordinal_task) == ("4", True)


def test_ordinal_tie_respects_declared_order_not_strings() -> None:
    task = TaskConfig(label_type="ordinal", labels=[2, 10])
    assert majority_label(["10", "2"], task) == ("2", True)


def test_empty_counts() -> None:
    assert majority_index([0, 0], ordinal=False) == (-1, False)


def test_judge_aggregation(ordinal_task: TaskConfig) -> None:
    ds = Dataset(
        task=ordinal_task,
        human=[HumanLabel("x", "h", "3")],
        judge=[
            JudgeRecord("x", "j", "4", 2),
            JudgeRecord("x", "j", "2", 0),
            JudgeRecord("x", "j", "4", 1),
            JudgeRecord("y", "j", None, 0),
        ],
    )
    assert ds.judge_labels("j", "first") == {"x": "2", "y": None}
    assert ds.judge_labels("j", "majority") == {"x": "4", "y": None}
