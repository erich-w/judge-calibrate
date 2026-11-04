from __future__ import annotations

from pathlib import Path

import pytest

from judgecal.config import TaskConfig


@pytest.fixture
def ordinal_task() -> TaskConfig:
    return TaskConfig(label_type="ordinal", labels=[1, 2, 3, 4, 5])


@pytest.fixture
def binary_task() -> TaskConfig:
    return TaskConfig(label_type="binary", labels=[0, 1], positive_label=1)


@pytest.fixture
def pairwise_task() -> TaskConfig:
    return TaskConfig(label_type="pairwise")


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path
