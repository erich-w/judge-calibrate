from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from judgecal.config import TaskConfig
from judgecal.data import Item
from judgecal.errors import JudgeCalInputError
from judgecal.judges import DiskCache, Judge, JudgeConfig, LLMJudge, build_judge, load_judge_config
from judgecal.judges.clients.anthropic import AnthropicClient
from judgecal.judges.clients.base import Completion, JudgeCalClientError
from judgecal.judges.clients.openai_compat import OpenAICompatClient
from judgecal.judges.parse import parse_label
from judgecal.judges.prompts import render_prompt, validate_template
from judgecal.synthetic import make_synthetic_dataset
from tests.conftest import write

ITEM = Item("x1", "What is 2+2?", "4", reference="4")
PAIR = Item("p1", "Q?", "first answer", response_b="second answer")


class FakeClient:
    """Replays scripted outputs and records prompts."""

    def __init__(self, outputs: list[str]) -> None:
        self.outputs = list(outputs)
        self.calls: list[str] = []

    @property
    def name(self) -> str:
        return "fake"

    @property
    def model(self) -> str:
        return "fake-model"

    def complete(
        self, system: str, prompt: str, *, temperature: float | None, max_tokens: int
    ) -> Completion:
        self.calls.append(prompt)
        return Completion(self.outputs.pop(0), tokens_in=10, tokens_out=3, latency_s=0.01)


# -- parsing ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"reasoning": "fine", "label": 4}', "4"),
        ('```json\n{"label": "5"}\n```', "5"),
        ('Sure! {"reasoning": "x", "score": "3"} hope that helps', "3"),
        ("Label: 2", "2"),
        ('{"label": "7"}', None),
        ("I think it's great", None),
        ("", None),
    ],
)
def test_parse_json(text: str, expected: str | None, ordinal_task: TaskConfig) -> None:
    assert parse_label(text, ordinal_task) == expected


def test_parse_regex_and_pairwise(pairwise_task: TaskConfig) -> None:
    assert parse_label("[[B]]", pairwise_task, "regex", r"\[\[(A|B|tie)\]\]") == "B"
    assert parse_label('{"verdict": "Tie"}', pairwise_task) == "tie"
    assert parse_label("[[C]]", pairwise_task, "regex", r"\[\[(\w+)\]\]") is None


# -- prompts --------------------------------------------------------------------------------------


def test_render_default_prompts(ordinal_task: TaskConfig, pairwise_task: TaskConfig) -> None:
    judge = LLMJudge(FakeClient([]))
    text = judge.render(ITEM, ordinal_task)
    assert "What is 2+2?" in text
    assert "[Reference answer]" in text
    assert "1 is the worst and 5 is the best" in text
    rev = judge.render(ITEM, ordinal_task.with_display(tuple(reversed(ordinal_task.labels))))
    assert "listed in this order): 5, 4, 3, 2, 1" in rev
    assert "1 is the worst and 5 is the best" in rev
    pair = judge.render(PAIR, pairwise_task)
    assert "[Response A]\nfirst answer" in pair
    assert "[Response B]\nsecond answer" in pair


def test_template_validation(ordinal_task: TaskConfig) -> None:
    with pytest.raises(JudgeCalInputError, match="unknown"):
        validate_template("Rate {answer}")
    with pytest.raises(JudgeCalInputError):
        validate_template("Rate {}")
    assert render_prompt("Q={prompt} A={response} {labels}", ITEM, ordinal_task) == (
        "Q=What is 2+2? A=4 1, 2, 3, 4, 5"
    )


# -- LLM judge --------------------------------------------------------------------------------------


def test_llm_judge_parses_and_counts_usage(ordinal_task: TaskConfig) -> None:
    judge = LLMJudge(FakeClient(['{"label": "4"}']))
    assert isinstance(judge, Judge)
    out = judge.judge(ITEM, ordinal_task)
    assert out.label == "4"
    assert out.usage.calls == 1
    assert out.usage.tokens_in == 10


def test_llm_judge_retries_once_then_records_none(ordinal_task: TaskConfig) -> None:
    client = FakeClient(["no idea", '{"label": "3"}'])
    assert LLMJudge(client).judge(ITEM, ordinal_task).label == "3"
    assert len(client.calls) == 2
    client = FakeClient(["no idea", "still none", "unused"])
    out = LLMJudge(client).judge(ITEM, ordinal_task)
    assert out.label is None
    assert out.raw_output == "still none"
    assert out.usage.calls == 2


def test_cache_hits_and_keys(tmp_path: Path, ordinal_task: TaskConfig) -> None:
    cache = DiskCache(tmp_path / "c")
    client = FakeClient(['{"label": "4"}', '{"label": "2"}'])
    judge = LLMJudge(client, cache=cache)
    first = judge.judge(ITEM, ordinal_task)
    again = judge.judge(ITEM, ordinal_task)
    assert again.label == first.label == "4"
    assert again.usage.cached_calls == 1
    assert len(client.calls) == 1
    other_run = judge.judge(ITEM, ordinal_task, run=1)  # run index is part of the key
    assert other_run.label == "2"
    assert len(client.calls) == 2
    assert any((tmp_path / "c").rglob("*.json"))


def test_cache_key_includes_client_params(tmp_path: Path, ordinal_task: TaskConfig) -> None:
    class EffortClient(FakeClient):
        def __init__(self, outputs: list[str], effort: str) -> None:
            super().__init__(outputs)
            self.effort = effort

        def cache_params(self) -> dict[str, Any]:
            return {"effort": self.effort}

    cache = DiskCache(tmp_path / "c")
    low = EffortClient(['{"label": "4"}'], "low")
    assert LLMJudge(low, cache=cache).judge(ITEM, ordinal_task).label == "4"
    # same model and prompt, different effort: must be a fresh call, not the cached verdict
    high = EffortClient(['{"label": "2"}'], "high")
    assert LLMJudge(high, cache=cache).judge(ITEM, ordinal_task).label == "2"
    assert len(high.calls) == 1
    # and the same effort again is served from the cache
    again = EffortClient([], "low")
    assert LLMJudge(again, cache=cache).judge(ITEM, ordinal_task).usage.cached_calls == 1
    assert AnthropicClient("m", effort="high", client=object()).cache_params() == {"effort": "high"}
    assert AnthropicClient("m", effort=None, client=object()).cache_params() == {}


def test_prompt_hash_changes_with_template(ordinal_task: TaskConfig) -> None:
    a = LLMJudge(FakeClient([])).prompt_hash(ordinal_task)
    b = LLMJudge(FakeClient([]), template="{prompt} {response}").prompt_hash(ordinal_task)
    assert a != b
    assert len(a) == 12


# -- clients (mocked transport, no network) ----------------------------------------------------


def test_openai_compat_client_success_and_retry() -> None:
    seen: list[dict[str, Any]] = []
    responses = [httpx.Response(503, text="busy"), None]

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        resp = responses.pop(0)
        if resp is not None:
            return resp
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer k"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"label": "A"}'}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 5},
            },
        )

    client = OpenAICompatClient(
        "m", "http://host/v1", "k", transport=httpx.MockTransport(handler), sleep=lambda _: None
    )
    out = client.complete("sys", "hello", temperature=0.0, max_tokens=8)
    assert out.text == '{"label": "A"}'
    assert (out.tokens_in, out.tokens_out) == (50, 5)
    assert seen[0]["messages"][1]["content"] == "hello"
    assert seen[0]["temperature"] == 0.0


def test_openai_compat_client_adapts_to_rejected_params() -> None:
    """OpenAI reasoning models reject max_tokens and temperature=0 (error texts as returned)."""
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if "max_tokens" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Unsupported parameter: 'max_tokens' is not supported with "
                        "this model. Use 'max_completion_tokens' instead.",
                        "param": "max_tokens",
                    }
                },
            )
        if "temperature" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Unsupported value: 'temperature' does not support 0 with "
                        "this model. Only the default (1) value is supported.",
                        "param": "temperature",
                    }
                },
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    slept: list[float] = []
    client = OpenAICompatClient(
        "m", "http://h", transport=httpx.MockTransport(handler), sleep=slept.append
    )
    assert client.complete("s", "p", temperature=0.0, max_tokens=8).text == "ok"
    assert len(seen) == 3
    assert seen[-1]["max_completion_tokens"] == 8
    assert "max_tokens" not in seen[-1] and "temperature" not in seen[-1]
    assert slept == []  # a rejected parameter is not a transient error: no backoff
    # the rewrite is remembered, so later calls succeed first time
    assert client.complete("s", "p2", temperature=0.0, max_tokens=8).text == "ok"
    assert len(seen) == 4


def test_openai_compat_client_does_not_adapt_unrelated_400() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(400, text="context length exceeded")

    client = OpenAICompatClient(
        "m", "http://h", transport=httpx.MockTransport(handler), sleep=lambda _: None
    )
    with pytest.raises(JudgeCalClientError, match="HTTP 400"):
        client.complete("s", "p", temperature=0.0, max_tokens=8)
    assert len(calls) == 1 and client.adaptations == []


def test_openai_compat_client_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def bad(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="nope")

    client = OpenAICompatClient(
        "m", "http://h", transport=httpx.MockTransport(bad), sleep=lambda _: None
    )
    with pytest.raises(JudgeCalClientError, match="HTTP 401"):
        client.complete("s", "p", temperature=None, max_tokens=4)
    monkeypatch.delenv("JUDGECAL_MODEL", raising=False)
    with pytest.raises(JudgeCalClientError, match="no model"):
        OpenAICompatClient()


def test_anthropic_client_with_injected_sdk() -> None:
    captured: dict[str, Any] = {}

    def create(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="thinking"),
                SimpleNamespace(type="text", text='{"label": "B"}'),
            ],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=40, output_tokens=9),
        )

    fake = SimpleNamespace(messages=SimpleNamespace(create=create))
    client = AnthropicClient("claude-haiku-5-5", client=fake)
    out = client.complete("sys", "prompt", temperature=0.7, max_tokens=1024)
    assert out.text == '{"label": "B"}'
    assert out.tokens_in == 40
    assert "temperature" not in captured  # current models reject sampling params
    assert captured["output_config"] == {"effort": "low"}
    assert captured["system"] == "sys"


def test_anthropic_client_through_real_sdk_with_mocked_http() -> None:
    """The real SDK accepts our request and parses a response; no network is used."""
    anthropic = pytest.importorskip("anthropic")
    httpx2 = pytest.importorskip("httpx2")
    seen: list[dict[str, Any]] = []

    def handler(request: Any) -> Any:
        seen.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [
                    {"type": "thinking", "thinking": "", "signature": "s"},
                    {"type": "text", "text": '{"label": "B"}'},
                ],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 40, "output_tokens": 9},
            },
        )

    sdk = anthropic.Anthropic(
        api_key="test",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    out = AnthropicClient("claude-haiku-5-5", client=sdk).complete(
        "sys", "prompt", temperature=0.0, max_tokens=4096
    )
    assert out.text == '{"label": "B"}'
    assert (out.tokens_in, out.tokens_out) == (40, 9)
    assert seen[0]["max_tokens"] == 4096
    assert seen[0]["output_config"] == {"effort": "low"}
    assert "temperature" not in seen[0]


def test_anthropic_client_warns_when_truncated() -> None:
    response = SimpleNamespace(content=[], stop_reason="max_tokens", usage=None)
    fake = SimpleNamespace(messages=SimpleNamespace(create=lambda **_: response))
    client = AnthropicClient("m", client=fake)
    with pytest.warns(UserWarning, match="max_tokens=8"):
        out = client.complete("s", "p", temperature=None, max_tokens=8)
    assert out.text == ""


# -- config / factory -----------------------------------------------------------------------------


def test_anthropic_max_tokens_default_leaves_room_for_thinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("anthropic")
    monkeypatch.setattr("anthropic.Anthropic", lambda **_: SimpleNamespace())
    assert build_judge(JudgeConfig(provider="anthropic", no_cache=True)).max_tokens == 4096
    explicit = JudgeConfig(provider="anthropic", max_tokens=99, no_cache=True)
    assert build_judge(explicit).max_tokens == 99


def test_judge_config_and_factory(tmp_path: Path) -> None:
    p = write(
        tmp_path / "judge.toml", 'provider = "openai"\nmodel = "llama3"\nbase_url = "http://x/v1"\n'
    )
    cfg = load_judge_config(p)
    judge = build_judge(cfg)
    assert isinstance(judge, LLMJudge)
    assert judge.judge_id == "llama3"
    assert judge.max_tokens == 512
    bad = write(tmp_path / "bad.toml", 'provider = "nope"\n')
    with pytest.raises(JudgeCalInputError, match="provider"):
        load_judge_config(bad)
    ds = make_synthetic_dataset("ordinal", n_items=5)
    sim = build_judge(JudgeConfig(provider="simulated", simulated={"leniency": 0.5}), ds)
    assert sim.judge_id == "simulated"
    with pytest.raises(JudgeCalInputError, match="human labels"):
        build_judge(JudgeConfig(provider="simulated"))
