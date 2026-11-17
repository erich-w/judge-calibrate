"""OpenAI-compatible ``/chat/completions`` client (OpenAI, Ollama, vLLM, LM Studio, ...)."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

import httpx

from judgecal.judges.clients.base import Completion, JudgeCalClientError

DEFAULT_BASE_URL = "http://localhost:11434/v1"  # Ollama
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


def adapt_rejected_params(body: dict[str, Any], status: int, error_text: str) -> str | None:
    """Rewrite ``body`` for a server that rejected one of its parameters; return what changed.

    OpenAI's reasoning models reject ``max_tokens`` (they take ``max_completion_tokens``) and any
    ``temperature`` but the default. Local servers (Ollama, vLLM, ...) accept both, so the body
    is only changed when the server names the parameter in a 400/422 error.
    """
    if status not in (400, 422):
        return None
    text = error_text.lower()
    if "max_tokens" in body and "max_completion_tokens" in text:
        body["max_completion_tokens"] = body.pop("max_tokens")
        return "max_tokens -> max_completion_tokens"
    if "temperature" in body and "temperature" in text and "unsupported" in text:
        del body["temperature"]
        return "temperature dropped"
    return None


class OpenAICompatClient:
    """Minimal synchronous client with retries on 429/5xx and transport errors.

    Configuration falls back to ``JUDGECAL_BASE_URL``, ``JUDGECAL_MODEL`` and
    ``JUDGECAL_API_KEY`` (or ``OPENAI_API_KEY``).
    """

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        *,
        timeout_s: float = 120.0,
        max_retries: int = 3,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        resolved = model or os.environ.get("JUDGECAL_MODEL")
        if not resolved:
            raise JudgeCalClientError("no model configured: pass model= or set JUDGECAL_MODEL")
        self._model = resolved
        self.base_url = (
            base_url or os.environ.get("JUDGECAL_BASE_URL") or DEFAULT_BASE_URL
        ).rstrip("/")
        key = api_key or os.environ.get("JUDGECAL_API_KEY") or os.environ.get("OPENAI_API_KEY")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self._http = httpx.Client(timeout=timeout_s, headers=headers, transport=transport)
        self.max_retries = max_retries
        self._sleep = sleep
        # Parameter rewrites learnt from server errors (see adapt_rejected_params); applied to
        # every later request so the error is paid for once per client, not once per call.
        self.adaptations: list[str] = []

    @property
    def name(self) -> str:
        return f"openai-compat:{self.base_url}"

    @property
    def model(self) -> str:
        return self._model

    def complete(
        self, system: str, prompt: str, *, temperature: float | None, max_tokens: int
    ) -> Completion:
        body: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            body["temperature"] = temperature
        self._apply_adaptations(body)
        url = f"{self.base_url}/chat/completions"
        last_error = "unknown error"
        attempt = 0
        adapted = 0
        while attempt <= self.max_retries:
            start = time.perf_counter()
            try:
                resp = self._http.post(url, json=body)
            except httpx.TransportError as exc:
                last_error = f"transport error: {exc}"
            else:
                if resp.status_code == 200:
                    return self._parse(resp, time.perf_counter() - start)
                last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                change = adapt_rejected_params(body, resp.status_code, resp.text)
                if change is not None and adapted < 2:  # at most both known rewrites
                    adapted += 1
                    self.adaptations.append(change)
                    continue  # resend at once; not a transient failure
                if resp.status_code not in RETRY_STATUS:
                    break
            if attempt < self.max_retries:
                self._sleep(min(2.0**attempt, 30.0))
            attempt += 1
        raise JudgeCalClientError(f"{self.name} ({self._model}) failed: {last_error}")

    def _apply_adaptations(self, body: dict[str, Any]) -> None:
        if "max_tokens -> max_completion_tokens" in self.adaptations and "max_tokens" in body:
            body["max_completion_tokens"] = body.pop("max_tokens")
        if "temperature dropped" in self.adaptations:
            body.pop("temperature", None)

    @staticmethod
    def _parse(resp: httpx.Response, latency: float) -> Completion:
        try:
            data = resp.json()
            text = data["choices"][0]["message"].get("content") or ""
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise JudgeCalClientError(f"malformed response: {resp.text[:300]}") from exc
        usage = data.get("usage") or {}
        return Completion(
            text=str(text),
            tokens_in=int(usage.get("prompt_tokens") or 0),
            tokens_out=int(usage.get("completion_tokens") or 0),
            latency_s=latency,
        )
