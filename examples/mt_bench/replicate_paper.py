"""Reproduce the MT-Bench agreement numbers of Zheng et al. (2023), Table 5, from our input files.

The paper's agreement is at the level of individual votes (experts only, no majority), with
"S1" counting ties and "S2" dropping them, so it is *not* the same quantity as the Judge Card's
headline. This is a check that the converted data is faithful to the source.

Usage: python examples/mt_bench/replicate_paper.py   (after mt_bench.py has written data/)
"""

from __future__ import annotations

import csv
import itertools
import re
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).parent / "data"
# (agreement %, votes) as printed in Table 5 of arXiv:2306.05685v4
PAPER = {
    ("GPT-4 vs experts", 1, "S1"): (66, 1343),
    ("GPT-4 vs experts", 1, "S2"): (85, 859),
    ("GPT-4 vs experts", 2, "S1"): (66, 1325),
    ("GPT-4 vs experts", 2, "S2"): (85, 864),
    ("experts vs experts", 1, "S1"): (63, 721),
    ("experts vs experts", 1, "S2"): (81, 479),
    ("experts vs experts", 2, "S1"): (67, 707),
    ("experts vs experts", 2, "S2"): (82, 474),
}


def _turn(item_id: str) -> int:
    match = re.match(r"q\d+-t(\d)-", item_id)
    assert match is not None
    return int(match.group(1))


def main() -> None:
    experts: dict[str, list[str]] = defaultdict(list)
    with (DATA / "human.csv").open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["annotator_id"].startswith("expert"):
                experts[row["item_id"]].append(row["label"])
    with (DATA / "judge_gpt4.csv").open(encoding="utf-8", newline="") as fh:
        gpt4 = {row["item_id"]: row["label"] for row in csv.DictReader(fh)}

    counts: dict[tuple[str, int, str], list[int]] = defaultdict(lambda: [0, 0])

    def add(name: str, turn: int, a: str, b: str) -> None:
        for setup in ("S1", "S2"):
            if setup == "S2" and "tie" in (a, b):
                continue
            counts[(name, turn, setup)][0] += a == b
            counts[(name, turn, setup)][1] += 1

    for item, votes in experts.items():
        turn = _turn(item)
        for v in votes:
            if item in gpt4:
                add("GPT-4 vs experts", turn, gpt4[item], v)
        for a, b in itertools.combinations(votes, 2):
            add("experts vs experts", turn, a, b)

    print(f"{'comparison':<20}{'turn':<6}{'setup':<7}{'ours':<16}paper")
    for key, (pct, votes) in PAPER.items():
        agree, total = counts[key]
        ours = f"{100 * agree / total:.1f}% ({total})" if total else "n/a"
        print(f"{key[0]:<20}{key[1]:<6}{key[2]:<7}{ours:<16}{pct}% ({votes})")

    raw = (DATA / "judge_gpt4.csv").open(encoding="utf-8", newline="")
    with raw as fh:
        winners = [row["raw_output"] for row in csv.DictReader(fh)]
    inconsistent = sum("inconsistent" in w for w in winners)
    print(
        f"\nGPT-4 changed its verdict when the order swapped on {inconsistent} of {len(winners)} pairs."
    )


if __name__ == "__main__":
    main()
