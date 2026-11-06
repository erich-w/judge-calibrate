"""Convert the MT-Bench human judgments (LMSYS) into judge-calibrate input files.

Dataset: ``lmsys/mt_bench_human_judgments`` on the Hugging Face Hub (licence CC-BY-4.0;
splits ``human`` -- ~3.3K expert pairwise votes -- and ``gpt4_pair`` -- GPT-4 pairwise
judgments on the same questions). Fields used: ``question_id``, ``model_a``, ``model_b``,
``winner`` (``model_a`` / ``model_b`` / ``tie``, and in ``gpt4_pair`` also
``tie (inconsistent)``: GPT-4 changed its verdict when the order was swapped), ``judge``,
``conversation_a`` / ``conversation_b`` (always both turns, as ``{"role", "content"}`` lists) and
``turn`` (1 or 2, the turn that was judged). ``gpt4_pair`` verdicts are already aggregated over
both presentation orders; the original ``winner`` string is kept in ``raw_output``.

The data is downloaded at run time and never committed (``examples/mt_bench/data/`` is
gitignored). Re-check the dataset card for the licence and field names before publishing results.

Items are one per ``(question_id, turn, model pair)``. The pair is put in alphabetical order so
that votes cast on (A, B) and (B, A) land on the same item; the verdict is swapped to match.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from judgecal.data import HumanLabel, Item, JudgeRecord
from judgecal.io import write_human, write_items, write_judge

DATASET_ID = "lmsys/mt_bench_human_judgments"
HERE = Path(__file__).parent


def _verdict(winner: str) -> str | None:
    w = str(winner).strip().lower()
    if w == "model_a":
        return "A"
    if w == "model_b":
        return "B"
    if w.startswith("tie"):
        return "tie"
    return None


def _messages(conv: Iterable[Mapping[str, Any]]) -> tuple[list[str], list[str]]:
    users, assistants = [], []
    for msg in conv:
        role = str(msg.get("role", "")).lower()
        (users if role == "user" else assistants).append(str(msg.get("content", "")))
    return users, assistants


def _render(conv: Iterable[Mapping[str, Any]], turn: int) -> tuple[str, str]:
    users, assistants = _messages(conv)
    if turn <= 1 or len(users) < 2:
        return users[0] if users else "", assistants[0] if assistants else ""
    prompt = f"{users[0]}\n\n[Follow-up question]\n{users[1]}"
    response = (
        f"[Answer to the first question]\n{assistants[0]}\n\n"
        f"[Answer to the follow-up]\n{assistants[1] if len(assistants) > 1 else ''}"
    )
    return prompt, response


def convert(
    human_rows: Iterable[Mapping[str, Any]], judge_rows: Iterable[Mapping[str, Any]] = ()
) -> tuple[list[Item], list[HumanLabel], list[JudgeRecord], dict[str, int]]:
    """Return items, human labels, judge records and counts of dropped rows."""
    items: dict[str, Item] = {}
    stats: dict[str, int] = defaultdict(int)

    def place(row: Mapping[str, Any]) -> tuple[str, str] | None:
        verdict = _verdict(row["winner"])
        if verdict is None:
            stats["unknown_winner"] += 1
            return None
        a, b = str(row["model_a"]), str(row["model_b"])
        turn = int(row.get("turn", 1))
        conv_a, conv_b = row["conversation_a"], row["conversation_b"]
        if b < a:  # canonical alphabetical order; swap the verdict to match
            a, b, conv_a, conv_b = b, a, conv_b, conv_a
            verdict = {"A": "B", "B": "A"}.get(verdict, verdict)
        item_id = f"q{row['question_id']}-t{turn}-{a}-vs-{b}"
        if item_id not in items:
            prompt, resp_a = _render(conv_a, turn)
            _, resp_b = _render(conv_b, turn)
            items[item_id] = Item(
                item_id=item_id,
                prompt=prompt,
                response=resp_a,
                response_b=resp_b,
                generator=a,
                generator_b=b,
                meta={"turn": turn},
            )
        return item_id, verdict

    human: list[HumanLabel] = []
    seen: set[tuple[str, str]] = set()
    for row in human_rows:
        placed = place(row)
        if placed is None:
            continue
        item_id, verdict = placed
        key = (item_id, str(row["judge"]))
        if key in seen:
            stats["duplicate_human_vote"] += 1
            continue
        seen.add(key)
        human.append(HumanLabel(item_id, key[1], verdict))

    judge: list[JudgeRecord] = []
    runs: dict[tuple[str, str], int] = defaultdict(int)
    for row in judge_rows:
        placed = place(row)
        if placed is None:
            continue
        item_id, verdict = placed
        jid = "gpt-4"  # all rows of the gpt4_pair split come from GPT-4 (pairwise prompt)
        run = runs[(item_id, jid)]
        runs[(item_id, jid)] += 1
        judge.append(JudgeRecord(item_id, jid, verdict, run, raw_output=str(row["winner"])))
    stats["items"] = len(items)
    stats["human_votes"] = len(human)
    stats["judge_votes"] = len(judge)
    return list(items.values()), human, judge, dict(stats)


def main() -> None:  # pragma: no cover - needs network access to the Hub
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=HERE / "data")
    args = parser.parse_args()
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "pip install datasets  (only needed to download the example data)"
        ) from exc
    ds = load_dataset(DATASET_ID)
    items, human, judge, stats = convert(ds["human"], ds["gpt4_pair"])
    write_items(args.out / "items.jsonl", items)
    write_human(args.out / "human.csv", human)
    write_judge(args.out / "judge_gpt4.csv", judge)
    print(f"wrote {args.out}: {stats}")


if __name__ == "__main__":  # pragma: no cover
    main()
