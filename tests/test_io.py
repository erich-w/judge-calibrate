from __future__ import annotations

from pathlib import Path

import pytest

from judgecal.config import TaskConfig
from judgecal.data import HumanLabel, Item, JudgeRecord
from judgecal.errors import JudgeCalInputError
from judgecal.io import (
    load_configs,
    load_dataset,
    load_human,
    load_items,
    load_judge,
    write_human,
    write_items,
    write_judge,
)
from tests.conftest import write


def test_load_task_with_sections(tmp_path: Path) -> None:
    p = write(
        tmp_path / "task.toml",
        'label_type = "ordinal"\nlabels = [1, 2, 3, 4, 5]\n\n[agreement]\nn_bootstrap = 50\n'
        "\n[probes]\nsample_size = 10\n",
    )
    task, agree, probes = load_configs(p)
    assert task.labels[-1] == "5"
    assert agree.n_bootstrap == 50
    assert probes.sample_size == 10


def test_load_task_errors_name_the_file(tmp_path: Path) -> None:
    p = write(tmp_path / "task.toml", 'label_type = "nominal"\nlabels = [1, 2]\n')
    with pytest.raises(JudgeCalInputError, match=r"task\.toml.*label_type"):
        load_configs(p)
    bad = write(tmp_path / "bad.toml", "label_type = \n")
    with pytest.raises(JudgeCalInputError, match="invalid TOML"):
        load_configs(bad)


def test_load_items_jsonl_and_csv(tmp_path: Path) -> None:
    jl = write(
        tmp_path / "items.jsonl",
        '{"item_id": "x1", "prompt": "p", "response": "r", "generator": "g",'
        ' "meta": {"lang": "en"}}\n'
        "\n"
        '{"item_id": 2, "prompt": "p2", "response": "r2"}\n',
    )
    items = load_items(jl)
    assert list(items) == ["x1", "2"]
    assert items["x1"].meta == {"lang": "en"}
    assert items["2"].reference is None
    csvp = write(tmp_path / "items.csv", "item_id,prompt,response,domain\nx1,p,r,science\n")
    assert load_items(csvp)["x1"].meta == {"domain": "science"}


def test_empty_response_b_is_kept_in_jsonl_but_missing_in_csv(
    tmp_path: Path, pairwise_task: TaskConfig
) -> None:
    jl = write(tmp_path / "e.jsonl", '{"item_id":"a","prompt":"","response":"x","response_b":""}\n')
    assert load_items(jl, pairwise_task)["a"].response_b == ""
    csvp = write(tmp_path / "e.csv", "item_id,prompt,response,response_b\na,p,x,\n")
    with pytest.raises(JudgeCalInputError, match="response_b"):
        load_items(csvp, pairwise_task)


def test_items_validation(tmp_path: Path, pairwise_task: TaskConfig) -> None:
    dup = write(tmp_path / "dup.jsonl", '{"item_id":"a","prompt":"","response":""}\n' * 2)
    with pytest.raises(JudgeCalInputError, match=r"dup\.jsonl:2: duplicate item_id"):
        load_items(dup)
    nopair = write(tmp_path / "np.jsonl", '{"item_id":"a","prompt":"","response":"x"}\n')
    with pytest.raises(JudgeCalInputError, match="response_b"):
        load_items(nopair, pairwise_task)
    badjson = write(tmp_path / "bad.jsonl", "{not json}\n")
    with pytest.raises(JudgeCalInputError, match=r"bad\.jsonl:1: invalid JSON"):
        load_items(badjson)
    with pytest.raises(JudgeCalInputError, match="unsupported file type"):
        load_items(write(tmp_path / "x.txt", "hi"))
    with pytest.raises(JudgeCalInputError, match="file not found"):
        load_items(tmp_path / "missing.jsonl")


def test_human_labels_validation_reports_row_and_value(
    tmp_path: Path, ordinal_task: TaskConfig
) -> None:
    p = write(tmp_path / "human.csv", "item_id,annotator_id,label\nx1,h1,3\nx1,h2,\nx2,h1,7\n")
    with pytest.raises(JudgeCalInputError) as info:
        load_human(p, ordinal_task)
    err = info.value
    assert err.row == 4
    assert err.value == "7"
    assert err.file is not None and err.file.endswith("human.csv")
    assert "human.csv:4" in str(err)


def test_human_missing_labels_and_duplicates(tmp_path: Path, ordinal_task: TaskConfig) -> None:
    ok = write(tmp_path / "h.csv", "item_id,annotator_id,label\nx1,h1,3\nx1,h2,\nx2,h1,5.0\n")
    labels = load_human(ok, ordinal_task)
    assert [(h.item_id, h.annotator_id, h.label) for h in labels] == [
        ("x1", "h1", "3"),
        ("x2", "h1", "5"),
    ]
    dup = write(tmp_path / "d.csv", "item_id,annotator_id,label\nx1,h1,3\nx1,h1,4\n")
    with pytest.raises(JudgeCalInputError, match="duplicate"):
        load_human(dup, ordinal_task)
    missing_col = write(tmp_path / "m.csv", "item_id,label\nx1,3\n")
    with pytest.raises(JudgeCalInputError, match="annotator_id"):
        load_human(missing_col, ordinal_task)


def test_unknown_item_rejected(tmp_path: Path, ordinal_task: TaskConfig) -> None:
    items = {"x1": Item("x1", "p", "r")}
    p = write(tmp_path / "h.csv", "item_id,annotator_id,label\nx9,h1,3\n")
    with pytest.raises(JudgeCalInputError, match="unknown item_id"):
        load_human(p, ordinal_task, items)


def test_load_judge(tmp_path: Path, ordinal_task: TaskConfig) -> None:
    p = write(
        tmp_path / "judge.csv",
        "item_id,judge_id,label,run,raw_output,latency_s,tokens_in,tokens_out\n"
        "x1,j,3,0,ok,0.5,100,5\nx1,j,,1,garbage,,,\nx2,j,4,,,,,\n",
    )
    recs = load_judge(p, ordinal_task)
    assert recs[0] == JudgeRecord("x1", "j", "3", 0, "ok", 0.5, 100, 5)
    assert recs[1].label is None and recs[1].run == 1
    assert recs[2].run == 0
    bad = write(tmp_path / "j2.csv", "item_id,judge_id,label,run\nx1,j,3,abc\n")
    with pytest.raises(JudgeCalInputError, match="run"):
        load_judge(bad, ordinal_task)
    bad2 = write(tmp_path / "j3.csv", "item_id,judge_id,label\nx1,j,9\n")
    with pytest.raises(JudgeCalInputError, match=r"j3\.csv:2"):
        load_judge(bad2, ordinal_task)


def test_roundtrip_writers(tmp_path: Path, ordinal_task: TaskConfig) -> None:
    items = [Item("a", "p", "r", generator="g", meta={"k": "v"}), Item("b", "p2", "r2")]
    human = [HumanLabel("a", "h1", "3"), HumanLabel("b", "h1", "4"), HumanLabel("a", "h2", "2")]
    judge = [JudgeRecord("a", "j", "3", 0, "x", 0.1, 10, 2), JudgeRecord("b", "j", None, 0)]
    write_items(tmp_path / "items.jsonl", items)
    write_human(tmp_path / "human.csv", human)
    write_judge(tmp_path / "judge.csv", judge)
    ds = load_dataset(
        ordinal_task,
        items=tmp_path / "items.jsonl",
        human=tmp_path / "human.csv",
        judge=tmp_path / "judge.csv",
    )
    assert ds.items["a"].meta == {"k": "v"}
    assert ds.annotators == ["h1", "h2"]
    assert ds.judge_labels("j") == {"a": "3", "b": None}
    assert ds.human_by_item()["a"] == {"h1": "3", "h2": "2"}


def test_dataset_without_items(tmp_path: Path, ordinal_task: TaskConfig) -> None:
    write(tmp_path / "h.csv", "item_id,annotator_id,label\nx1,h1,3\n")
    ds = load_dataset(ordinal_task, human=tmp_path / "h.csv")
    assert set(ds.items) == {"x1"}
