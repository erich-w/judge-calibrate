"""Exception and warning types."""

from __future__ import annotations

from pathlib import Path


class JudgeCalError(Exception):
    """Base class for all judge-calibrate errors."""


class JudgeCalInputError(JudgeCalError, ValueError):
    """An input file or value failed validation.

    Carries the file, the (1-based) row and the offending value so the message can point the
    user straight at the problem.
    """

    def __init__(
        self,
        message: str,
        *,
        file: str | Path | None = None,
        row: int | None = None,
        value: object = None,
    ) -> None:
        self.file = str(file) if file is not None else None
        self.row = row
        self.value = value
        self.reason = message
        location = ""
        if self.file is not None:
            location = self.file + (f":{row}" if row is not None else "")
            location += ": "
        suffix = f" (value: {value!r})" if value is not None else ""
        super().__init__(f"{location}{message}{suffix}")


class JudgeCalWarning(UserWarning):
    """A statistic is undefined or unreliable (e.g. kappa with expected agreement = 1)."""
