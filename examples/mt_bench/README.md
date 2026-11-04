# Real data: MT-Bench human judgments

[`lmsys/mt_bench_human_judgments`](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments)
holds about 3.3K expert pairwise votes on MT-Bench questions for six chatbots (Zheng et al., 2023,
[arXiv:2306.05685](https://arxiv.org/abs/2306.05685)). The split `human` has the expert votes and
the split `gpt4_pair` has GPT-4's pairwise judgments. Licence: CC-BY-4.0, per the dataset card.
Check the card before you publish results. The data is **not** committed: `data/` is gitignored.

```bash
pip install datasets                                   # only for downloading
python examples/mt_bench/mt_bench.py                   # -> examples/mt_bench/data/

# 1. Offline: how much does GPT-4-as-judge agree with the experts? (no API calls)
judgecal agree --items examples/mt_bench/data/items.jsonl \
  --human examples/mt_bench/data/human.csv --judge examples/mt_bench/data/judge_gpt4.csv \
  --task examples/mt_bench/task.toml --out examples/mt_bench/out/agreement.json

# 2. Live: probe a cheap local judge (Ollama, llama3.1:8b) for bias. The CLI prints the
#    estimated number of calls/tokens and asks before running.
judgecal probe --items examples/mt_bench/data/items.jsonl --task examples/mt_bench/task.toml \
  --judge-config examples/mt_bench/judge.toml --human examples/mt_bench/data/human.csv \
  --probes position,verbosity,stability --mitigations swap --sample 100 \
  --out examples/mt_bench/out/probes.json

judgecal card --agreement examples/mt_bench/out/agreement.json \
  --probes examples/mt_bench/out/probes.json --out examples/mt_bench/out/judge_card.md
```

Notes:

- Each item is one `(question, turn, model pair)`. The pair is put in alphabetical order, so votes
  cast on either presentation order land on the same item (the verdict is swapped to match).
  `tie (bothbad)` counts as `tie`.
- Several experts voted on many items, so the human ceiling (leave-one-annotator-out) and the α
  replacement test are both available.
- `task.toml` sets `judge_family = "gpt-4"`, so `agree` also runs the offline self-preference
  check: does GPT-4 favour GPT-4's answers more than the experts do?
- The 3.3K items are a small sample per model pair; read the CIs.

**Status:** the converter is unit-tested against rows shaped like the dataset card
(`tests/test_mt_bench_example.py`). The download and the live Ollama run were not executed in the
environment this repo was built in, because it had no access to the Hugging Face Hub. That is why
no MT-Bench card is shown in the main README yet.
