"""JSON serialisation of the Judge Card (round-trips through :class:`JudgeCard`)."""

from __future__ import annotations

from pathlib import Path

from judgecal.card.model import JudgeCard


def card_to_json(card: JudgeCard) -> str:
    return card.model_dump_json(indent=2)


def load_card(path: str | Path) -> JudgeCard:
    return JudgeCard.model_validate_json(Path(path).read_text(encoding="utf-8"))
