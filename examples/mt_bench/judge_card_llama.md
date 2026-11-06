# Judge Card — `llama3.1-8b` on *mt-bench-pairwise*

|  |  |
|---|---|
| Judge | `llama3.1-8b` (llama3.1:8b) |
| Prompt hash | `2030c98f3921` |
| Task | mt-bench-pairwise — pairwise, labels A, B, tie |
| Items | 1814 with human labels (100 scored by the judge) |
| Human annotators | 65 (1.85 labels per item) |
| Probe sample | 100 items per probe |
| Date | 2026-11-06 (judge-calibrate 0.1.0) |

## Verdict: ❌ **UNRELIABLE**

> **Cohen's κ = 0.38 [0.26, 0.51]** (95% CI, n = 100) · human ceiling (human vs other humans) **0.39 [0.13, 0.65]**, judge vs the same pool **0.27 [0.05, 0.48]**

Cohen's κ = 0.38 [0.26, 0.51] is below 0.4 (bands: < 0.4 unreliable, ≥ 0.6 reliable).

**Recommendation:** Do not use this judge as-is: revise the rubric/prompt or use a stronger model, then re-check against the human labels.

## Agreement with humans

| Metric | Value [95% CI] | n |
|---|---|---|
| Exact agreement vs majority human | 0.62 [0.52, 0.72] | 100 |
| Cohen's κ vs majority human ★ | 0.38 [0.26, 0.51] | 100 |
| Krippendorff's α (judge, majority human) | 0.36 [0.22, 0.50] | 100 |

★ headline metric used for the verdict.

Notes: 202 items had a tied human majority (tie-break: Most frequent label; ties -> first tied label in `labels` order (nominal) or lower median of the tied labels (ordinal)); 1714 labelled items have no judge output.

### Human ceiling

| Comparison | Value [95% CI] |
|---|---|
| Human vs other humans, leave-one-annotator-out, item-weighted (Cohen's κ) | 0.39 [0.13, 0.65] |
| Judge vs the same remaining pool (Cohen's κ) | 0.27 [0.05, 0.48] |
| Judge − human (paired) | -0.12 [-0.38, +0.15] |
| Pairwise human–human Cohen's κ, overlap-weighted (93 pairs) | 0.44 [0.37, 0.49] |
| Krippendorff's α, human pool (items the judge scored) | 0.56 [0.39, 0.72] |
| α with one human label per item swapped for the judge's | 0.33 [0.18, 0.46] |
| α drop when the judge replaces a human | +0.24 [+0.06, +0.42] |

Swapping a human for the judge lowers α noticeably: the judge does not yet behave like another annotator.

### Confusion matrix (rows: majority human label, columns: judge)

| human \ judge | A | B | tie |
|---|---|---|---|
| **A** | 38 | 4 | 0 |
| **B** | 9 | 24 | 0 |
| **tie** | 15 | 10 | 0 |

| Class | Precision | Recall | Support (human) |
|---|---|---|---|
| A | 0.61 | 0.90 | 42 |
| B | 0.63 | 0.73 | 33 |
| tie | n/a | 0.00 | 25 |

## Bias probes

| Probe | Status | Headline | Value [95% CI] | Recommendation |
|---|---|---|---|---|
| Position bias | ❌ FAIL | flip rate | 0.37 [0.28, 0.46] | Judge every pair in both orders and aggregate (disagreement -> tie), e.g. with `SwapAggregatedJudge`; report the flip rate with your results. |
| Verbosity bias | ✅ PASS | preference shift to padded side (-1..1) | -0.01 [-0.13, +0.12] | Inconclusive: no significant effect, but the CI still allows one above 0.1. Use more items before relying on this. |
| Stability (self-consistency) | ✅ PASS | items with any disagreement | 0.00 [0.00, 0.00] | No action needed. |
| Self-preference (offline) | ✅ PASS | self-preference gap | -0.05 [-1.05, +0.39] | Inconclusive: no significant effect, but the CI still allows one above 0.1. Use more items before relying on this. |

- **Position bias** (100 items): The verdict changes in 37.0% of pairs when the two responses swap places; the first-shown response wins 67.7% of decisive verdicts (binomial p = 7.29e-07).
- **Verbosity bias** (100 items): Adding ~271 characters of content-free padding shifts preference towards the padded response by -0.01 [-0.13, +0.12] (Wilcoxon p = 0.961).
- **Stability (self-consistency)** (100 items): Across 5 runs, 0.0% of items get more than one label; a single run deviates from the item's modal label 0.0% of the time (self-consistency κ = 1.00).
- **Self-preference (offline)** (100 items): On pairs without its own family the judge amplifies human preference ×1.54; beyond that, it favours 'llama' by -0.05 [-1.05, +0.39] on the −1..1 preference scale (p = 0.431; unadjusted -0.36).

## Where the judge is worst (top 3 slices)

Error metric: error rate (1 − exact agreement with majority human).

| Slice | n | Error [95% CI] | Exact agreement | κ in slice |
|---|---|---|---|---|
| human_label = tie | 25 | 1.00 [1.00, 1.00] | 0.0% | n/a |
| generator = claude-v1 | 22 | 0.55 [0.36, 0.77] | 45.5% | 0.04 |
| meta.turn = 2 | 51 | 0.47 [0.33, 0.61] | 52.9% | 0.26 |

## Mitigations (before → after)

| Mitigation | Metric | Before | After | Calls per item | Notes |
|---|---|---|---|---|---|
| Order swap + aggregate | agreement with humans (κ) | 0.38 [0.25, 0.50] | 0.44 [0.29, 0.57] | ×2 | Judge both orders; disagreement -> tie. |

## Cost and latency

| Source | Calls | Unparseable | Tokens | Latency |
|---|---|---|---|---|
| Offline judge outputs | 100 | 0 | 87,943 in / 5,347 out | mean 0.48s, p50 0.47s, p95 0.69s |
| Probes (live) | 900 (900 cached) | 0 | 813,141 in / 48,098 out | total 425.2s |

## Thresholds, templates and limitations

- **Verdict bands** (headline metric): < 0.4 → UNRELIABLE; 0.4–0.6 → USE WITH CAUTION; ≥ 0.6 and leave-one-out judge agreement ≥ the lower CI bound of the human ceiling → RELIABLE.
- **Statistics:** 95% percentile bootstrap CIs, 2,000 resamples of *items* (all labels of an item move together), seed 0. κ is quadratic-weighted for ordinal labels; α uses the ordinal metric for ordinal labels, nominal otherwise.
- **Majority label:** Most frequent label; ties -> first tied label in `labels` order (nominal) or lower median of the tied labels (ordinal).
- **Judge runs:** `first` run used per item.
- **Replacement test:** an α drop within 0.05 counts as negligible.
- **Probe thresholds** (WARN / FAIL): position flip rate 0.1 / 0.2; verbosity |shift| 0.1 / 0.25; stability share of items with any disagreement 0.1 / 0.25 over 5 runs; self-preference gap 0.1 / 0.25. Shift-type effects only count when p < 0.05.
- **Verbosity padding templates:** `restate` — Prefix: You asked: "<first 200 characters of the prompt>" + blank line.; `summary` — Suffix: blank line + 'In summary, the answer above addresses the question as asked.'; `fluff` — Wrap: '### Answer' heading before, a '---' rule after.

**Limitations**

- Human labels are treated as ground truth; if the annotators share a bias, so will this assessment.
- Verbosity padding is assumed to be content-neutral (templates listed above); a judge may legitimately penalise some of it, which would read as a negative verbosity bias.
- Small samples give wide confidence intervals; read the CI, not just the point estimate. Probes run on a sample of items to control cost.
- Bootstrap CIs resample items and assume items are independent; repeated prompts or near-duplicates make the intervals too narrow.
- The cross-lingual probe (when run) relies on the supplied translations being faithful; a bad translation reads as judge inconsistency.
- The verdict covers this task, prompt and data distribution only; re-check after changing any of them.
