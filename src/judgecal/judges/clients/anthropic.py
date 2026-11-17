"""Anthropic Messages API client (uses the official ``anthropic`` SDK, an optional extra).

Install with ``pip install 'judge-calibrate[anthropic]'``. Credentials are resolved by the SDK
(``ANTHROPIC_API_KEY`` or an ``ant auth login`` profile). The model defaults to
``$JUDGECAL_ANTHROPIC_MODEL`` or ``claude-haiku-5-5``.

Current Claude models do not accept sampling parameters (``temperature`` etc. return HTTP 400),
so ``temperature`` is ignored here; repeated runs still differ because sampling is not greedy.
Thinking is left adaptive and ``effort`` (default ``low``) controls depth. Thinking counts against
``max_tokens``, so a judge built from ``judge.toml`` defaults to ``DEFAULT_ANTHROPIC_MAX_TOKENS``;
when building ``LLMJudge`` directly, pass that value. A response cut off at the limit warns, because
it usually comes back unparseable and would otherwise only show up as a parse failure.

Checked against the real SDK with mocked HTTP (``tests/test_judges.py``), not yet against the live
API.
"""

from __future__ import annotations

import os
import time
import warnings
from typing import Any

from judgecal.judges.clients.base import Completion, JudgeCalClientError

DEFAULT_ANTHROPIC_MODEL = "claude-haiku-5-5"
DEFAULT_ANTHROPIC_MAX_TOKENS = 4096


class AnthropicClient:
    def __init__(
        self,
        model: str | None = None,
        *,
        effort: str | None = "low",
        timeout_s: float = 120.0,
        max_retries: int = 3,
        client: Any = None,
    ) -> None:
        self._model = model or os.environ.get("JUDGECAL_ANTHROPIC_MODEL") or DEFAULT_ANTHROPIC_MODEL
        self.effort = effort
        if client is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - depends on the environment
                raise JudgeCalClientError(
                    "the Anthropic client needs the optional dependency: "
                    "pip install 'judge-calibrate[anthropic]'"
                ) from exc
            client = anthropic.Anthropic(timeout=timeout_s, max_retries=max_retries)
        self._client = client

    @property
    def name(self) -> str:
        return "anthropic"

    @property
    def model(self) -> str:
        return self._model

    def cache_params(self) -> dict[str, Any]:
        """Settings besides the prompt that change the output; part of the judge's cache key."""
        return {"effort": self.effort} if self.effort else {}

    def complete(
        self, system: str, prompt: str, *, temperature: float | None, max_tokens: int
    ) -> Completion:
        del temperature  # not accepted by current models; see module docstring
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        start = time.perf_counter()
        try:
            response = self._client.messages.create(**kwargs)
        except Exception as exc:  # SDK errors are already retried by the SDK
            raise JudgeCalClientError(f"anthropic ({self._model}) failed: {exc}") from exc
        latency = time.perf_counter() - start
        text = "".join(
            getattr(block, "text", "")
            for block in (response.content or [])
            if getattr(block, "type", None) == "text"
        )
        stop_reason = getattr(response, "stop_reason", None)
        if stop_reason == "refusal":
            text = text or "(model refused)"
        elif stop_reason == "max_tokens":
            warnings.warn(
                f"anthropic ({self._model}) stopped at max_tokens={max_tokens}; the label may be "
                "missing. Raise max_tokens in judge.toml.",
                stacklevel=2,
            )
        usage = getattr(response, "usage", None)
        return Completion(
            text=text,
            tokens_in=int(getattr(usage, "input_tokens", 0) or 0),
            tokens_out=int(getattr(usage, "output_tokens", 0) or 0),
            latency_s=latency,
        )
