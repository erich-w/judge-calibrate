"""The MT-Bench converter, on rows shaped like the dataset card (no network)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

from judgecal.agreement import analyze_agreement
from judgecal.config import AgreementConfig, TaskConfig
from judgecal.data import Dataset

PATH = Path(__file__).parents[1] / "examples" / "mt_bench" / "mt_bench.py"


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("mt_bench_example", PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _conv(q1: str, a1: str, q2: str = "", a2: str = "") -> list[dict[str, str]]:
    conv = [{"role": "user", "content": q1}, {"role": "assistant", "content": a1}]
    if q2:
        conv += [{"role": "user", "content": q2}, {"role": "assistant", "content": a2}]
    return conv


def _row(qid: int, a: str, b: str, winner: str, judge: object, turn: int = 1) -> dict[str, object]:
    return {
        "question_id": qid,
        "model_a": a,
        "model_b": b,
        "winner": winner,
        "judge": judge,
        "turn": turn,
        "conversation_a": _conv("Q?", f"answer by {a}", "Follow?", f"second by {a}"),
        "conversation_b": _conv("Q?", f"answer by {b}", "Follow?", f"second by {b}"),
    }


def test_convert_canonicalises_order_and_maps_verdicts() -> None:
    mod = _module()
    human = [
        _row(81, "vicuna-13b", "gpt-4", "model_b", "author_0"),  # reversed order -> swapped
        _row(81, "gpt-4", "vicuna-13b", "model_a", "author_1"),
        _row(81, "gpt-4", "vicuna-13b", "tie (bothbad)", "author_2"),
        _row(81, "gpt-4", "vicuna-13b", "model_b", "author_2"),  # duplicate vote, dropped
        _row(82, "claude-v1", "gpt-4", "model_a", "author_0", turn=2),
    ]
    gpt4 = [
        _row(81, "vicuna-13b", "gpt-4", "model_b", "gpt4_pair"),
        _row(82, "claude-v1", "gpt-4", "tie (inconsistent)", "gpt4_pair", turn=2),
    ]
    items, labels, judge, stats = mod.convert(human, gpt4)
    by_id = {it.item_id: it for it in items}
    assert set(by_id) == {"q81-t1-gpt-4-vs-vicuna-13b", "q82-t2-claude-v1-vs-gpt-4"}
    it = by_id["q81-t1-gpt-4-vs-vicuna-13b"]
    assert it.generator == "gpt-4"
    assert it.response == "answer by gpt-4"
    assert [(h.annotator_id, h.label) for h in labels if h.item_id == it.item_id] == [
        ("author_0", "A"),
        ("author_1", "A"),
        ("author_2", "tie"),
    ]
    assert stats["duplicate_human_vote"] == 1
    t2 = by_id["q82-t2-claude-v1-vs-gpt-4"]
    assert "[Follow-up question]" in t2.prompt
    assert "second by claude-v1" in t2.response
    assert judge[0].label == "A"
    assert judge[0].judge_id == "gpt-4"
    assert judge[1].label == "tie"
    assert judge[1].raw_output == "tie (inconsistent)"

    task = TaskConfig(label_type="pairwise")
    ds = Dataset(task=task, items=by_id, human=labels, judge=judge)
    report = analyze_agreement(ds, config=AgreementConfig(n_bootstrap=20))
    assert report.n_items == 2
