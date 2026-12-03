# judge-calibrate

[![PyPI](https://img.shields.io/pypi/v/judge-calibrate)](https://pypi.org/project/judge-calibrate/)
[![CI](https://github.com/erich-w/judge-calibrate/actions/workflows/ci.yml/badge.svg)](https://github.com/erich-w/judge-calibrate/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24787115.svg)](https://doi.org/10.5281/zenodo.24787115)

**How much should you trust your LLM-as-judge?** `judge-calibrate` measures a judge's agreement
with human labels against the human–human ceiling, probes it for position, verbosity, scale and
stability bias, and summarises the result in a one-page **Judge Card**.

![Judge Card produced by `judgecal demo` (top part)](docs/judge_card.png)

*Top half of the card from `judgecal demo`: a simulated judge with known, injected biases (lenient,
length-loving, unstable, scale-sensitive, and favouring its own model family). The tool flags
each of these.*

## Why

LLM judges are the default way to evaluate RAG systems, chatbots and generation quality, but most
pipelines never check whether the judge agrees with people or carries the known biases. This tool
turns that check into a routine step: labels and judge outputs go in, and a card comes out. The
card says whether the judge is reliable enough, where it fails, and which mitigations to try.

## Quickstart (offline, no API key)

```bash
git clone https://github.com/erich-w/judge-calibrate && cd judge-calibrate
uv sync --all-extras
uv run judgecal demo                 # biased simulated judge -> judgecal_demo/judge_card_*.md
uv run judgecal demo --clean         # unbiased simulated judge -> probes PASS
```

The demo also writes its inputs to `judgecal_demo/inputs/{ordinal,pairwise}/` (`--clean`:
`{ordinal,pairwise}_clean/`). Run the real workflow on the biased ones:

```bash
D=judgecal_demo/inputs/ordinal
uv run judgecal agree --items $D/items.jsonl --human $D/human.csv --judge $D/judge.csv --task $D/task.toml
uv run judgecal probe --items $D/items.jsonl --task $D/task.toml --judge-config $D/judge.toml --human $D/human.csv
uv run judgecal card --out judge_card.md --json judge_card.json
```

## What you get

| Section of the card | What it answers |
|---|---|
| Verdict | `RELIABLE` / `USE WITH CAUTION` / `UNRELIABLE`, with the headline number, its CI and the human ceiling next to it |
| Agreement | κ (quadratic-weighted for ordinal), Krippendorff's α, accuracy, Spearman/Kendall, mean signed error, confusion matrix, per-class precision/recall |
| Human ceiling | Leave-one-annotator-out agreement (human vs other humans, judge vs the *same* pool; annotators weighted by items), pairwise human κ, and the α **replacement test** (one human label per item swapped for the judge's) |
| Bias probes | PASS/WARN/FAIL per probe with headline number, CI and a recommendation |
| Worst slices | Top 3 slices by error (by generator, any `meta` field, human label class) |
| Cost | Calls, unparseable outputs, tokens, latency |
| Fine print | Every threshold, the padding templates, the tie-break rule and the limitations |

Every statistic has a 95% bootstrap CI: 2,000 resamples of **items** with a fixed seed. All
labels of a resampled item move together.

## Input formats

**`items.jsonl`**: one object per line. `reference` is optional. `response_b` / `generator_b`
are only used by pairwise tasks. Items may also be a CSV, where extra columns become `meta`.

```json
{"item_id": "x1", "prompt": "...", "response": "...", "reference": "...",
 "response_b": "...", "generator": "model-a", "generator_b": "model-b", "meta": {"domain": "finance"}}
```

**`human.csv`**: `item_id, annotator_id, label`. Several annotators per item are allowed, and
so are missing labels (an empty cell, or simply no row).

**`judge.csv`**: `item_id, judge_id, label[, run, raw_output, latency_s, tokens_in, tokens_out]`.
An empty label means "unparseable", which is counted on the card. Repeated `run`s per item add
an offline stability check and a majority-vote comparison.

**`task.toml`**:

```toml
label_type = "ordinal"          # binary | categorical | ordinal | pairwise
labels = [1, 2, 3, 4, 5]        # declared order is the scale order for ordinal
# positive_label = 1            # binary only (default: last label)
# pairwise labels default to ["A", "B", "tie"]

[agreement]                     # optional overrides (see judgecal.config.AgreementConfig)
n_bootstrap = 2000
reliable_at = 0.6
unreliable_below = 0.4

[probes]                        # optional overrides (see judgecal.config.ProbeConfig)
sample_size = 100
position_flip_warn = 0.10
```

Every label is checked against `labels`. A bad value raises `JudgeCalInputError` naming the file,
the row and the value, for example `human.csv:4: label not in task labels ['1', ..., '5'] (value: '7')`.

## Agreement metrics

| Metric | Label types | Notes |
|---|---|---|
| Exact agreement vs majority human | all | Majority tie-break is deterministic and documented; ties are counted |
| Cohen's κ | binary, categorical, pairwise | NaN + warning when expected agreement = 1 |
| Quadratic-weighted κ | ordinal | Uses the declared label order (`"10"` after `"2"`), not string order |
| Krippendorff's α | all | Nominal or **ordinal** distance metric; missing data; any number of raters |
| Spearman ρ, Kendall τ-b vs mean human score | ordinal | |
| Confusion matrix, per-class precision/recall | all (P/R shown for nominal) | Rows: majority human; columns: judge |
| Mean signed error (judge − human) | ordinal | > 0 means more lenient than humans |
| Human ceiling | ≥ 2 annotators | Leave-one-annotator-out, pairwise human κ, α replacement test |

The κ and α implementations are checked against `scikit-learn` and `krippendorff` on hundreds
of randomised label sets (both are dev-only test oracles; neither is imported at runtime).

**Verdict bands** (configurable and printed on the card): headline < 0.4 → `UNRELIABLE`;
0.4–0.6 → `USE WITH CAUTION`; ≥ 0.6 → `RELIABLE`, but only if the judge's leave-one-out
agreement is at least the lower CI bound of the human ceiling. Otherwise it is downgraded to
`USE WITH CAUTION`.

## Bias probes

Probes need a live judge (simulated or LLM). Each runs on a sample (default 100 items). Before an
LLM run, `judgecal probe` prints the estimated calls and tokens and asks for confirmation (skip
with `--yes`).

| Probe | Method | Headline | Reference |
|---|---|---|---|
| Position (pairwise) | Judge each pair in both orders, map A↔B back (ties stay ties) | Flip rate; first-position win rate with binomial test | Zheng et al. 2023; Wang et al. 2023 |
| Verbosity | Deterministic, content-neutral padding (restate question, generic summary sentence, formatting); re-judge | Mean score shift (paired Wilcoxon); for pairwise, preference shift to the padded side | Zheng et al. 2023 |
| Stability | Re-run each item N times (default 5) | Share of items with any disagreement; per-run deviation rate; self-consistency κ | |
| Scale sensitivity (ordinal) | Same rubric with the scale listed in reverse, and on a 1–2k scale (rescaled back) | Spearman ρ between versions; mean shift in original label steps | |
| Cross-lingual consistency | Same response in EN vs 中文 vs Bahasa Indonesia (translations supplied in `meta.translations`) | Mean shift per language (ordinal/binary) or label change rate | |
| Self-preference | Judge − human residuals by `generator`; own family (`judge_family`) vs the rest. Also runs **offline** from `judge.csv` (`judgecal agree --judge-family gpt-4`) | Residual gap with CI. Pairwise: own-family preference beyond how much the judge amplifies human preference on pairs without its family, so a merely decisive judge is not flagged | Panickssery et al. 2024; Zheng et al. 2023 |

Shift-type effects only WARN/FAIL when they are statistically significant (p < 0.05). All
thresholds live in `ProbeConfig` and are printed on the card.

## Mitigations

Both helpers wrap any judge and are judges themselves, so the probes and the agreement analysis
work on them unchanged.

| Helper | What it does | Cost |
|---|---|---|
| `SwapAggregatedJudge(judge)` | Judges a pair in both orders; disagreement becomes `tie` | 2 calls per item |
| `MajorityVoteJudge(judge, n=5)` | Majority label over `n` samples (documented tie-break) | `n` calls per item |

`judgecal probe ... --human human.csv --mitigations swap,majority` adds a **before → after**
table to the card, showing agreement with humans on the probe sample with and without each
mitigation. The demo card also shows the targeted bias before and after (flip rate, run
disagreement). If `judge.csv` has repeated `run`s, the card compares the first run with the
majority vote over runs at no extra cost.

## Judges

`judge.toml` picks the judge used by `judgecal probe`:

```toml
provider = "openai"                    # any OpenAI-compatible server: Ollama, vLLM, OpenAI, ...
model = "llama3.1:8b"                  # or $JUDGECAL_MODEL
base_url = "http://localhost:11434/v1" # or $JUDGECAL_BASE_URL; key from $JUDGECAL_API_KEY
temperature = 0.0
max_tokens = 512
# prompt_template = "..."              # str.format fields: {prompt} {response} {response_b}
#                                      # {reference} {reference_block} {criterion} {scale}
#                                      # {labels} {output_instructions}
# output = "regex"; label_pattern = "\\[\\[(A|B|tie)\\]\\]"
```

- `provider = "anthropic"` uses the official SDK (`uv sync --extra anthropic`, credentials from
  `ANTHROPIC_API_KEY`). The model defaults to `claude-haiku-5-5` and `max_tokens` to 4096, because
  thinking counts against it. Current Claude models reject sampling parameters, so `temperature`
  is not sent. **Not yet run against the live API:** it is tested through the real SDK with mocked
  HTTP only. Live runs so far used the OpenAI-compatible client with Ollama.
- `provider = "simulated"` uses `SimulatedJudge` with the parameters in a `[simulated]` table.
- Output is parsed strictly: a JSON `{"label": ...}` or a regex with one group. Unparseable
  output is retried once, then recorded as `None` and counted.
- Every call goes through a disk cache keyed by client, model, prompt hash, temperature and run
  index (`.judgecal_cache/`, or `$JUDGECAL_CACHE_DIR`). Re-running a probe costs nothing.

## CI gate

Fail a build when the judge drifts:

```python
from judgecal.card import load_card
from judgecal.gates import assert_judge_reliable


def test_judge_is_trustworthy():
    assert_judge_reliable(load_card("judge_card.json"), min_kappa=0.6, max_position_flip=0.1)
```

or from the shell (exit code 1 on failure):

```bash
judgecal check judge_card.json --min-kappa 0.6 --max-position-flip 0.1 --no-probe-fail --use-ci
```

`--use-ci` compares the pessimistic end of the CI instead of the point estimate. Checks whose
statistic is missing (for example, a probe that was not run) pass unless `--strict` is given.

## Cross-lingual inputs

To run the cross-lingual probe, give each item its translations:

```json
{"item_id": "x1", "prompt": "...", "response": "The answer is ...",
 "meta": {"translations": {"zh": "答案是……", "id": "Jawabannya adalah ..."}}}
```

For pairwise items, use `{"zh": {"response": "...", "response_b": "..."}}`. A `prompt` key can be
added too. Languages are set with `[probes] languages = ["zh", "id"]`. The probe can only be as
good as the translations.

## Real data: GPT-4 as a judge on MT-Bench

[`examples/mt_bench/`](examples/mt_bench/) checks GPT-4's pairwise verdicts against the expert votes
in `lmsys/mt_bench_human_judgments` (CC-BY-4.0; downloaded at run time, never committed). Full
card: [`judge_card_gpt4.md`](examples/mt_bench/judge_card_gpt4.md).

| | Result [95% CI] |
|---|---|
| Verdict | ⚠️ USE WITH CAUTION: κ = 0.51 [0.48, 0.54] on 1,814 items |
| Human ceiling (human vs other humans) | 0.51 [0.47, 0.55]; GPT-4 vs the same pool 0.49 [0.44, 0.52] |
| Replacing a human label with GPT-4's | α drop +0.00 [-0.03, +0.03]: behaves like another annotator |
| Self-preference | ⚠️ favours GPT-4's own answers by +0.17 [+0.09, +0.24] on a −1..1 scale, beyond its general ×1.15 amplification of human preference |
| Order sensitivity | Verdict changes when the two answers swap on 380 of 2,400 pairs (15.8%) |

GPT-4 is about as reliable as one more expert here, but the experts themselves agree only
moderately, so the band says "caution" for both. `replicate_paper.py` reproduces all eight GPT-4/expert
and expert/expert agreement figures in Table 5 of Zheng et al., vote counts included, so the
converted data is faithful to the source.

A cheap local judge fares worse. With `llama3.1:8b` through Ollama (100 items per probe,
[`judge_card_llama.md`](examples/mt_bench/judge_card_llama.md)), the verdict is ❌ UNRELIABLE at
κ = 0.38 [0.26, 0.51], and its verdict flips on 37% [28%, 46%] of pairs when the answers swap.

## Python API

```python
from judgecal.agreement import analyze_agreement
from judgecal.card import build_card
from judgecal.io import load_configs, load_dataset
from judgecal.judges import SimulatedJudge
from judgecal.probes import run_probes

task, agree_cfg, probe_cfg = load_configs("task.toml")
ds = load_dataset(task, items="items.jsonl", human="human.csv", judge="judge.csv")
report = analyze_agreement(ds, config=agree_cfg)
print(report.verdict.label, report.verdict.headline.fmt())

# Any object with .judge_id and .judge(item, task, run=0) -> JudgeOutput is a judge.
judge = SimulatedJudge.from_dataset(ds, position_bias=0.2, verbosity_slope=0.3)
results = run_probes(judge, list(ds.items.values()), task, config=probe_cfg)
```

`SimulatedJudge` derives its labels from the human labels and then applies exactly the biases
you give it (`noise`, `leniency`, `position_bias`, `verbosity_slope`, `instability`,
`scale_bias`, ...). The test suite uses it to check that each probe reports **PASS** for an
unbiased judge, and for an injected bias reports **WARN/FAIL** with a measured size close to the
injected one.

## Limitations

- **Human labels are treated as ground truth.** If your annotators share a bias, the judge is
  rewarded for sharing it.
- **The padding is assumed to be content-neutral.** A judge may reasonably penalise a restated
  question; that would show up as a (negative) verbosity effect. The templates are listed on
  every card.
- **Small samples give wide CIs.** Read the interval, not just the point. Probes run on a
  sample to control cost.
- **Item independence.** The bootstrap assumes items are independent; near-duplicate prompts
  make the intervals too narrow.
- A verdict holds for one task, prompt and data distribution. Re-check whenever any of them
  changes.

## References

- Zheng, L. et al. "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena." NeurIPS 2023
  Datasets and Benchmarks. [arXiv:2306.05685](https://arxiv.org/abs/2306.05685). Position,
  verbosity and self-enhancement bias; human–human vs GPT-4–human agreement.
- Wang, P. et al. "Large Language Models are not Fair Evaluators." 2023.
  [arXiv:2305.17926](https://arxiv.org/abs/2305.17926). Position bias and balanced-position
  calibration.
- Panickssery, A., Bowman, S. R., Feng, S. "LLM Evaluators Recognize and Favor Their Own
  Generations." NeurIPS 2024. [arXiv:2404.13076](https://arxiv.org/abs/2404.13076). Self-preference.
- Krippendorff, K. *Content Analysis: An Introduction to Its Methodology.* SAGE. Krippendorff's α,
  coincidence matrices and the ordinal metric.
- Cohen, J. (1960) "A coefficient of agreement for nominal scales"; Cohen, J. (1968) "Weighted
  kappa". The κ statistics.

## Installation

```bash
pip install judge-calibrate
pip install "judge-calibrate[anthropic]"    # + the Anthropic client
```

Requires Python ≥ 3.10. The runtime dependencies are numpy, scipy, pydantic, httpx, typer and
rich (plus `tomli` on 3.10).

## Development

```bash
uv sync --all-extras
uv run pytest -q                                   # no network; < 60 s
uv run ruff check . && uv run ruff format --check .
uv run mypy src
```

CI runs all of the above plus `judgecal demo` on Python 3.10–3.12. The README screenshot is the
demo card, rendered with `docs/render_card_html.py` and captured with headless Chrome.

## Citation

If `judge-calibrate` helps your work, please cite it (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{judge_calibrate,
  author  = {Erich},
  title   = {judge-calibrate: how much should you trust your LLM-as-judge?},
  year    = {2026},
  url     = {https://github.com/erich-w/judge-calibrate},
  doi     = {10.5281/zenodo.24787115},
  version = {0.1.0}
}
```

Please also cite the papers behind the metrics and probes you rely on (see [References](#references)).

## How it was built

Built with [Claude Code](https://claude.com/claude-code) as an AI pair programmer, working
from a written specification, with tests, strict type checks and CI as the bar for every
change. Commits written with Claude carry a `Co-Authored-By: Claude` trailer.

## Licence

MIT. See [LICENSE](LICENSE).
