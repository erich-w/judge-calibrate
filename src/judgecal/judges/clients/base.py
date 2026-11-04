"""Client protocol shared by the OpenAI-compatible and Anthropic clients."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from judgecal.errors import JudgeCalError


class JudgeCalClientError(JudgeCalError):
    """A model call failed after retries (network, auth, quota, malformed response)."""


@dataclass(frozen=True)
class Completion:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_s: float = 0.0


@runtime_checkable
class ChatClient(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def model(self) -> str: ...

    def complete(
        self, system: str, prompt: str, *, temperature: float | None, max_tokens: int
    ) -> Completion: ...
