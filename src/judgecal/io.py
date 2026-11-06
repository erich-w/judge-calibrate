"""Loaders, validation and writers for items, human labels, judge outputs and task configs.

Every validation failure raises :class:`~judgecal.errors.JudgeCalInputError` naming the file,
the 1-based row (CSV: the header is row 1; JSONL: line number) and the offending value.
"""

from __future__ import annotations

import csv
import json
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from judgecal.config import AgreementConfig, ProbeConfig, TaskConfig
from judgecal.data import Dataset, HumanLabel, Item, JudgeRecord
from judgecal.errors import JudgeCalInputError

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised on 3.10 in CI
    import tomli as tomllib

ITEM_FIELDS = (
    "item_id",
    "prompt",
    "response",
    "reference",
    "response_b",
    "generator",
    "generator_b",
)
HUMAN_COLUMNS = ("item_id", "annotator_id", "label")
JUDGE_COLUMNS = ("item_id", "judge_id", "label")
JUDGE_OPTIONAL = ("run", "raw_output", "latency_s", "tokens_in", "tokens_out")


# -- generic row readers ------------------------------------------------------------------------


def _iter_rows(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield ``(row_number, record)`` from a ``.csv`` or ``.jsonl`` file."""
    if not path.exists():
        raise JudgeCalInputError("file not found", file=path)
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        with path.open(encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise JudgeCalInputError(
                        f"invalid JSON: {exc.msg}", file=path, row=lineno
                    ) from exc
                if not isinstance(obj, dict):
                    raise JudgeCalInputError(
                        "each line must be a JSON object", file=path, row=lineno
                    )
                yield lineno, obj
    elif suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open(encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delimiter)
            if reader.fieldnames is None:
                raise JudgeCalInputError("empty file (no header row)", file=path, row=1)
            reader.fieldnames = [f.strip() for f in reader.fieldnames]
            for rowno, row in enumerate(reader, start=2):
                if None in row:
                    raise JudgeCalInputError(
                        "row has more fields than the header", file=path, row=rowno
                    )
                yield rowno, {k: v for k, v in row.items() if k is not None}
    else:
        raise JudgeCalInputError(
            "unsupported file type; use .csv, .tsv or .jsonl", file=path, value=path.suffix
        )


def _require_columns(
    path: Path, row: int, record: Mapping[str, Any], columns: Sequence[str]
) -> None:
    missing = [c for c in columns if c not in record]
    if missing:
        raise JudgeCalInputError(f"missing required column(s) {missing}", file=path, row=row)


def _text(value: Any) -> str | None:
    """Normalise an optional text cell: ``None``/empty -> ``None``."""
    if value is None:
        return None
    s = str(value) if not isinstance(value, str) else value
    return s if s.strip() != "" else None


def _id(path: Path, row: int, value: Any, column: str) -> str:
    text = _text(value)
    if text is None:
        raise JudgeCalInputError(f"`{column}` must not be empty", file=path, row=row)
    return text.strip()


# -- task config --------------------------------------------------------------------------------


def _read_toml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise JudgeCalInputError("file not found", file=path)
    try:
        with path.open("rb") as fh:
            data: dict[str, Any] = tomllib.load(fh)
            return data
    except tomllib.TOMLDecodeError as exc:
        raise JudgeCalInputError(f"invalid TOML: {exc}", file=path) from exc


def _validation_message(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err["loc"]) or "config"
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)


def load_configs(path: str | Path) -> tuple[TaskConfig, AgreementConfig, ProbeConfig]:
    """Load ``task.toml``: task keys plus optional ``[agreement]`` and ``[probes]`` tables."""
    p = Path(path)
    raw = _read_toml(p)
    agreement_raw = raw.pop("agreement", {})
    probes_raw = raw.pop("probes", {})
    try:
        task = TaskConfig.model_validate(raw)
        agreement = AgreementConfig.model_validate(agreement_raw)
        probes = ProbeConfig.model_validate(probes_raw)
    except ValidationError as exc:
        raise JudgeCalInputError(_validation_message(exc), file=p) from exc
    return task, agreement, probes


def load_task(path: str | Path) -> TaskConfig:
    return load_configs(path)[0]


# -- items ---------------------------------------------------------------------------------------


def load_items(path: str | Path, task: TaskConfig | None = None) -> dict[str, Item]:
    """Load items from JSONL (``meta`` object) or CSV (extra columns become ``meta``)."""
    p = Path(path)
    items: dict[str, Item] = {}
    for row, rec in _iter_rows(p):
        _require_columns(p, row, rec, ("item_id", "prompt", "response"))
        item_id = _id(p, row, rec["item_id"], "item_id")
        if item_id in items:
            raise JudgeCalInputError("duplicate item_id", file=p, row=row, value=item_id)
        meta_raw = rec.get("meta")
        if meta_raw is None:
            meta: dict[str, Any] = {}
        elif isinstance(meta_raw, dict):
            meta = dict(meta_raw)
        elif isinstance(meta_raw, str) and meta_raw.strip():
            try:
                parsed = json.loads(meta_raw)
            except json.JSONDecodeError as exc:
                raise JudgeCalInputError(
                    "`meta` is not valid JSON", file=p, row=row, value=meta_raw
                ) from exc
            if not isinstance(parsed, dict):
                raise JudgeCalInputError(
                    "`meta` must be an object", file=p, row=row, value=meta_raw
                )
            meta = parsed
        else:
            meta = {}
        for key, value in rec.items():
            if key not in ITEM_FIELDS and key != "meta" and _text(value) is not None:
                meta.setdefault(key, value)
        item = Item(
            item_id=item_id,
            prompt=str(rec.get("prompt") or ""),
            response=str(rec.get("response") or ""),
            reference=_text(rec.get("reference")),
            # In JSONL, "" is a real (empty) model answer; in CSV an empty cell means missing.
            response_b=(
                raw_b
                if isinstance(raw_b := rec.get("response_b"), str)
                and p.suffix.lower() in {".jsonl", ".ndjson"}
                else _text(raw_b)
            ),
            generator=_text(rec.get("generator")),
            generator_b=_text(rec.get("generator_b")),
            meta=meta,
        )
        if task is not None and task.label_type == "pairwise" and item.response_b is None:
            raise JudgeCalInputError(
                "pairwise tasks need `response_b` for every item", file=p, row=row, value=item_id
            )
        items[item_id] = item
    if not items:
        raise JudgeCalInputError("no items found", file=p)
    return items


# -- labels --------------------------------------------------------------------------------------


def _check_known(p: Path, row: int, item_id: str, known: Mapping[str, Item] | None) -> None:
    if known is not None and item_id not in known:
        raise JudgeCalInputError(
            "unknown item_id (not in items file)", file=p, row=row, value=item_id
        )


def _label(p: Path, row: int, raw: Any, task: TaskConfig) -> str:
    label = task.canonicalize(raw)
    if label is None:
        raise JudgeCalInputError(
            f"label not in task labels {list(task.labels)}", file=p, row=row, value=raw
        )
    return label


def load_human(
    path: str | Path, task: TaskConfig, items: Mapping[str, Item] | None = None
) -> list[HumanLabel]:
    """Load ``item_id, annotator_id, label`` rows. Empty labels are treated as missing."""
    p = Path(path)
    seen: set[tuple[str, str]] = set()
    out: list[HumanLabel] = []
    for row, rec in _iter_rows(p):
        _require_columns(p, row, rec, HUMAN_COLUMNS)
        item_id = _id(p, row, rec["item_id"], "item_id")
        annotator = _id(p, row, rec["annotator_id"], "annotator_id")
        _check_known(p, row, item_id, items)
        if _text(rec["label"]) is None:
            continue  # missing label
        label = _label(p, row, rec["label"], task)
        key = (item_id, annotator)
        if key in seen:
            raise JudgeCalInputError(
                "duplicate label for (item_id, annotator_id)", file=p, row=row, value=key
            )
        seen.add(key)
        out.append(HumanLabel(item_id, annotator, label))
    if not out:
        raise JudgeCalInputError("no human labels found", file=p)
    return out


def _opt_number(p: Path, row: int, rec: Mapping[str, Any], column: str, kind: type) -> Any:
    text = _text(rec.get(column))
    if text is None:
        return None
    try:
        value = kind(float(text)) if kind is int else kind(text)
    except (TypeError, ValueError) as exc:
        raise JudgeCalInputError(
            f"`{column}` must be a number", file=p, row=row, value=text
        ) from exc
    if kind is int and float(text) != value:
        raise JudgeCalInputError(f"`{column}` must be an integer", file=p, row=row, value=text)
    return value


def load_judge(
    path: str | Path, task: TaskConfig, items: Mapping[str, Item] | None = None
) -> list[JudgeRecord]:
    """Load judge outputs. An empty label means the judge's output could not be parsed."""
    p = Path(path)
    seen: set[tuple[str, str, int]] = set()
    out: list[JudgeRecord] = []
    for row, rec in _iter_rows(p):
        _require_columns(p, row, rec, JUDGE_COLUMNS)
        item_id = _id(p, row, rec["item_id"], "item_id")
        judge_id = _id(p, row, rec["judge_id"], "judge_id")
        _check_known(p, row, item_id, items)
        run = _opt_number(p, row, rec, "run", int)
        run = 0 if run is None else run
        if run < 0:
            raise JudgeCalInputError("`run` must be >= 0", file=p, row=row, value=run)
        label = None if _text(rec["label"]) is None else _label(p, row, rec["label"], task)
        key = (item_id, judge_id, run)
        if key in seen:
            raise JudgeCalInputError(
                "duplicate (item_id, judge_id, run)", file=p, row=row, value=key
            )
        seen.add(key)
        out.append(
            JudgeRecord(
                item_id=item_id,
                judge_id=judge_id,
                label=label,
                run=run,
                raw_output=_text(rec.get("raw_output")),
                latency_s=_opt_number(p, row, rec, "latency_s", float),
                tokens_in=_opt_number(p, row, rec, "tokens_in", int),
                tokens_out=_opt_number(p, row, rec, "tokens_out", int),
            )
        )
    if not out:
        raise JudgeCalInputError("no judge outputs found", file=p)
    return out


def load_dataset(
    task: TaskConfig,
    *,
    human: str | Path,
    judge: str | Path | None = None,
    items: str | Path | None = None,
) -> Dataset:
    """Load everything for one task; items are optional for the agreement analysis."""
    item_map = load_items(items, task) if items is not None else None
    human_labels = load_human(human, task, item_map)
    judge_records = load_judge(judge, task, item_map) if judge is not None else []
    if item_map is None:
        ids = {h.item_id for h in human_labels} | {r.item_id for r in judge_records}
        item_map = {i: Item(item_id=i, prompt="", response="") for i in sorted(ids)}
    return Dataset(task=task, items=item_map, human=human_labels, judge=judge_records)


# -- writers -------------------------------------------------------------------------------------


def write_items(path: str | Path, items: Sequence[Item]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for it in items:
            rec: dict[str, Any] = {
                "item_id": it.item_id,
                "prompt": it.prompt,
                "response": it.response,
            }
            for key in ("reference", "response_b", "generator", "generator_b"):
                value = getattr(it, key)
                if value is not None:
                    rec[key] = value
            rec["meta"] = dict(it.meta)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_human(path: str | Path, labels: Sequence[HumanLabel]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(HUMAN_COLUMNS)
        for h in labels:
            w.writerow([h.item_id, h.annotator_id, h.label])


def write_judge(path: str | Path, records: Sequence[JudgeRecord]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(JUDGE_COLUMNS + JUDGE_OPTIONAL)
        for r in records:
            w.writerow(
                [
                    r.item_id,
                    r.judge_id,
                    r.label if r.label is not None else "",
                    r.run,
                    r.raw_output or "",
                    "" if r.latency_s is None else f"{r.latency_s:.4f}",
                    "" if r.tokens_in is None else r.tokens_in,
                    "" if r.tokens_out is None else r.tokens_out,
                ]
            )
