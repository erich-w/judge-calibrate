"""An LLM-backed judge: prompt template + chat client + strict parser + disk cache."""

from __future__ import annotations

import math

from judgecal.config import TaskConfig
from judgecal.data import Item, JudgeOutput, Usage
from judgecal.judges.cache import DiskCache
from judgecal.judges.clients.base import ChatClient
from judgecal.judges.parse import OutputFormat, parse_label
from judgecal.judges.prompts import (
    DEFAULT_SYSTEM,
    default_template,
    render_prompt,
    text_hash,
    validate_template,
)

MAX_ATTEMPTS = 2  # first try + one retry when the output cannot be parsed


def estimate_tokens(text: str) -> int:
    """Rough token count (~4 characters per token) for cost estimates before any call."""
    return max(1, math.ceil(len(text) / 4))


class LLMJudge:
    """Judge items with a chat model.

    Unparseable output is retried once (as a separate, separately cached call); if it still
    cannot be parsed the label is ``None`` and the raw output is kept for the card.
    """

    def __init__(
        self,
        client: ChatClient,
        *,
        template: str | None = None,
        system: str = DEFAULT_SYSTEM,
        temperature: float | None = 0.0,
        max_tokens: int = 512,
        output: OutputFormat = "json",
        label_pattern: str | None = None,
        cache: DiskCache | None = None,
        judge_id: str | None = None,
    ) -> None:
        if template is not None:
            validate_template(template)
        self.client = client
        self.template = template
        self.system = system
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.output: OutputFormat = output
        self.label_pattern = label_pattern
        self.cache = cache
        self._judge_id = judge_id or f"{client.model}"

    @property
    def judge_id(self) -> str:
        return self._judge_id

    def template_for(self, task: TaskConfig) -> str:
        return self.template if self.template is not None else default_template(task)

    def prompt_hash(self, task: TaskConfig) -> str:
        """Short hash of the system prompt + template, shown in the Judge Card header."""
        return text_hash(self.system, self.template_for(task))[:12]

    def render(self, item: Item, task: TaskConfig) -> str:
        return render_prompt(self.template_for(task), item, task)

    def estimate_call_tokens(self, item: Item, task: TaskConfig) -> tuple[int, int]:
        """(input, output) token estimate for one call on ``item``."""
        return estimate_tokens(self.system + self.render(item, task)), self.max_tokens

    def judge(self, item: Item, task: TaskConfig, *, run: int = 0) -> JudgeOutput:
        prompt = self.render(item, task)
        usage = Usage()
        raw = ""
        # Client settings that change the output (e.g. Anthropic `effort`). Only added to the key
        # when a client declares some, so caches of clients without any stay valid.
        params_fn = getattr(self.client, "cache_params", None)
        client_params = params_fn() if callable(params_fn) else None
        extra = {"client_params": client_params} if client_params else {}
        for attempt in range(MAX_ATTEMPTS):
            key = DiskCache.key(
                client=self.client.name,
                model=self.client.model,
                prompt=text_hash(self.system, prompt),
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                run=run,
                attempt=attempt,
                **extra,
            )
            cached = self.cache.get(key) if self.cache is not None else None
            if cached is not None:
                raw = str(cached.get("text", ""))
                usage = usage + Usage(
                    calls=1,
                    tokens_in=int(cached.get("tokens_in", 0)),
                    tokens_out=int(cached.get("tokens_out", 0)),
                    latency_s=float(cached.get("latency_s", 0.0)),
                    cached_calls=1,
                )
            else:
                completion = self.client.complete(
                    self.system, prompt, temperature=self.temperature, max_tokens=self.max_tokens
                )
                raw = completion.text
                usage = usage + Usage(
                    calls=1,
                    tokens_in=completion.tokens_in,
                    tokens_out=completion.tokens_out,
                    latency_s=completion.latency_s,
                )
                if self.cache is not None:
                    self.cache.set(
                        key,
                        {
                            "text": completion.text,
                            "tokens_in": completion.tokens_in,
                            "tokens_out": completion.tokens_out,
                            "latency_s": completion.latency_s,
                        },
                    )
            label = parse_label(raw, task, self.output, self.label_pattern)
            if label is not None:
                return JudgeOutput(label=label, raw_output=raw, usage=usage)
        return JudgeOutput(label=None, raw_output=raw, usage=usage)
