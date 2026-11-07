"""Build a judge from ``judge.toml``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from judgecal.data import Dataset
from judgecal.errors import JudgeCalInputError
from judgecal.judges.base import Judge
from judgecal.judges.cache import DiskCache
from judgecal.judges.parse import OutputFormat

DEFAULT_MAX_TOKENS = 512


class JudgeConfig(BaseModel):
    """Judge settings. Unset model/base URL fall back to environment variables.

    Example ``judge.toml``::

        provider = "openai"          # openai (any OpenAI-compatible server) | anthropic | simulated
        model = "llama3.1:8b"        # or $JUDGECAL_MODEL
        base_url = "http://localhost:11434/v1"   # or $JUDGECAL_BASE_URL
        temperature = 0.0
        max_tokens = 512             # default: 512, or 4096 for anthropic (thinking counts)
    """

    model_config = ConfigDict(extra="forbid")

    provider: Literal["openai", "anthropic", "simulated"] = "openai"
    model: str | None = None
    base_url: str | None = None
    judge_id: str | None = None
    temperature: float | None = 0.0
    max_tokens: int | None = Field(None, ge=1, description="Default depends on the provider.")
    effort: str | None = Field("low", description="Anthropic only: output_config.effort.")
    timeout_s: float = 120.0
    system_prompt: str | None = None
    prompt_template: str | None = None
    output: OutputFormat = "json"
    label_pattern: str | None = None
    cache_dir: str | None = None
    no_cache: bool = False
    simulated: dict[str, Any] = Field(
        default_factory=dict, description="SimulatedJudge parameters (provider = simulated)."
    )


def load_judge_config(path: str | Path) -> JudgeConfig:
    from judgecal.io import _read_toml, _validation_message

    p = Path(path)
    raw = _read_toml(p)
    try:
        return JudgeConfig.model_validate(raw)
    except ValidationError as exc:
        raise JudgeCalInputError(_validation_message(exc), file=p) from exc


def build_judge(cfg: JudgeConfig, dataset: Dataset | None = None) -> Judge:
    """Instantiate the configured judge. The simulated provider needs a dataset with human labels."""
    if cfg.provider == "simulated":
        from judgecal.judges.simulated import SimulatedJudge

        if dataset is None or not dataset.human:
            raise JudgeCalInputError("provider = 'simulated' needs human labels (--human)")
        params = dict(cfg.simulated)
        params.setdefault("judge_id", cfg.judge_id or "simulated")
        return SimulatedJudge.from_dataset(dataset, **params)

    from judgecal.judges.clients.base import ChatClient
    from judgecal.judges.llm import LLMJudge
    from judgecal.judges.prompts import DEFAULT_SYSTEM

    client: ChatClient
    if cfg.provider == "anthropic":
        from judgecal.judges.clients.anthropic import (
            DEFAULT_ANTHROPIC_MAX_TOKENS,
            AnthropicClient,
        )

        client = AnthropicClient(cfg.model, effort=cfg.effort, timeout_s=cfg.timeout_s)
        max_tokens = cfg.max_tokens or DEFAULT_ANTHROPIC_MAX_TOKENS
    else:
        from judgecal.judges.clients.openai_compat import OpenAICompatClient

        client = OpenAICompatClient(cfg.model, cfg.base_url, timeout_s=cfg.timeout_s)
        max_tokens = cfg.max_tokens or DEFAULT_MAX_TOKENS
    return LLMJudge(
        client,
        template=cfg.prompt_template,
        system=cfg.system_prompt or DEFAULT_SYSTEM,
        temperature=cfg.temperature,
        max_tokens=max_tokens,
        output=cfg.output,
        label_pattern=cfg.label_pattern,
        cache=None if cfg.no_cache else DiskCache(cfg.cache_dir),
        judge_id=cfg.judge_id,
    )
