"""Write a ``judge.csv`` for the local judge, on the same sample as ``probe --mitigations``.

The probe's before/after comparison already judged these items, so with the same judge config and
sample size every call comes from the disk cache. Prints how many calls were not cached.

Usage: python examples/mt_bench/judge_local.py [--sample 100]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from judgecal.data import JudgeRecord
from judgecal.io import load_configs, load_human, load_items, write_judge
from judgecal.judges import build_judge, load_judge_config
from judgecal.probes import sample_items

HERE = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample", type=int, default=100)
    parser.add_argument("--out", type=Path, default=HERE / "out" / "judge_local.csv")
    args = parser.parse_args()
    task, _, cfg = load_configs(HERE / "task.toml")
    cfg = cfg.model_copy(update={"sample_size": args.sample})
    items = load_items(HERE / "data" / "items.jsonl", task)
    labelled = {h.item_id for h in load_human(HERE / "data" / "human.csv", task, items)}
    sample = sample_items([it for it in items.values() if it.item_id in labelled], cfg)
    judge = build_judge(load_judge_config(HERE / "judge.toml"))
    records, fresh = [], 0
    for item in sample:
        out = judge.judge(item, task)
        fresh += out.usage.calls - out.usage.cached_calls
        records.append(
            JudgeRecord(
                item.item_id,
                judge.judge_id,
                out.label,
                raw_output=out.raw_output,
                latency_s=out.usage.latency_s,
                tokens_in=out.usage.tokens_in,
                tokens_out=out.usage.tokens_out,
            )
        )
    write_judge(args.out, records)
    print(f"wrote {args.out}: {len(records)} items, {fresh} calls not served from the cache")


if __name__ == "__main__":
    main()
