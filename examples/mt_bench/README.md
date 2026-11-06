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

# 2. Live: probe a cheap local judge (Ollama, llama3.1:8b; about 7 minutes on an RTX 5080).
#    The CLI prints the estimated calls and tokens and asks before running.
judgecal probe --items examples/mt_bench/data/items.jsonl --task examples/mt_bench/task.toml \
  --judge-config examples/mt_bench/judge.toml --human examples/mt_bench/data/human.csv \
  --probes position,verbosity,stability --mitigations swap --sample 100 \
  --out examples/mt_bench/out/probes.json

# 3. The local judge's verdicts on the same sample (all from the cache), then its card.
python examples/mt_bench/judge_local.py
judgecal agree --items examples/mt_bench/data/items.jsonl \
  --human examples/mt_bench/data/human.csv --judge examples/mt_bench/out/judge_local.csv \
  --task examples/mt_bench/task.toml --judge-family llama --out examples/mt_bench/out/agreement_local.json
judgecal card --agreement examples/mt_bench/out/agreement_local.json \
  --probes examples/mt_bench/out/probes.json --out examples/mt_bench/judge_card_llama.md
```

To check the conversion against the paper (vote-level agreement, Table 5):

```bash
python examples/mt_bench/replicate_paper.py
```

```text
comparison          turn  setup  ours            paper
GPT-4 vs experts    1     S1     66.0% (1343)    66% (1343)
GPT-4 vs experts    1     S2     84.6% (859)     85% (859)
GPT-4 vs experts    2     S1     65.7% (1325)    66% (1325)
GPT-4 vs experts    2     S2     84.6% (864)     85% (864)
experts vs experts  1     S1     63.0% (721)     63% (721)
experts vs experts  1     S2     81.0% (479)     81% (479)
experts vs experts  2     S1     66.6% (707)     67% (707)
experts vs experts  2     S2     81.9% (474)     82% (474)
```

## Results: GPT-4 (offline, all 1,814 labelled items)

The committed [`judge_card_gpt4.md`](judge_card_gpt4.md) (+ `.json`) is the output of step 1.

- **GPT-4 sits at the human ceiling, and the ceiling is low.** κ = 0.51 [0.48, 0.54] vs majority
  human; human vs other humans 0.51 [0.47, 0.55]; GPT-4 vs the same pool 0.49 [0.44, 0.52]. The
  verdict is USE WITH CAUTION because the band is absolute: experts do not clear it either.
  The paper's "over 80%" is vote-level agreement with ties dropped, a different and easier number.
- **Self-preference: WARN.** Unadjusted, GPT-4 prefers its own answers by +0.24 more than experts.
  It also amplifies human preference ×1.15 on pairs not involving it, so part of that is
  decisiveness; the excess is +0.17 [+0.09, +0.24]. This shows association, not cause: it cannot
  rule out that GPT-4 sees quality in its answers that the experts' votes miss.
- **Order sensitivity.** `gpt4_pair` verdicts already aggregate both orders, and 380 of 2,400
  (15.8%) are marked `tie (inconsistent)`. The paper's 35% inconsistency is a harder test on two
  similar GPT-3.5 answers, so the two figures are not comparable.

## Results: llama3.1:8b (live, 100 items per probe)

[`judge_card_llama.md`](judge_card_llama.md) is a real run: 1,200 planned calls on a local GPU,
no unparseable outputs, no truncated prompts.

- **Verdict: UNRELIABLE.** κ = 0.38 [0.26, 0.51] on 100 items, with a CI that reaches into the next
  band. It never answered `tie`, so it missed all 25 items where the experts' majority was a tie.
- **Position bias: FAIL.** The verdict changes on 37% [28%, 46%] of pairs when the answers swap, and
  the first-shown answer wins 68% of decisive verdicts. This is the clearest finding.
- **Order swapping helps a little, if at all.** κ goes from 0.38 [0.25, 0.50] to 0.44 [0.29, 0.57]; the
  intervals overlap heavily, so this sample cannot show an improvement.
- **Verbosity: no effect detected, but inconclusive** (-0.01 [-0.13, +0.12], WARN threshold 0.10).
- **Self-preference: inconclusive** (-0.05 [-1.05, +0.39]); 100 items are far too few for it.
- **Stability: PASS, but expected.** This ran at temperature 0, where a local model repeats itself. It
  says nothing about sampling at a higher temperature.

Notes:

- Items are one per `(question, turn, model pair)`, and the pair is put in alphabetical order, so
  votes cast on either presentation order land on the same item (the verdict is swapped to match).
  `tie (inconsistent)` counts as `tie`, as in the paper.
- The panel is sparse: 65 annotators, 1.85 labels per item, and 853 of the 1,814 items have one
  vote. Those items count for the majority-label metrics but give no human-human comparison.
- `llama-13b` gave five empty answers on one question; they are kept as real (empty) responses.
