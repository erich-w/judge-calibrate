# Judge Card — `gpt-4` on *mt-bench-pairwise*

|  |  |
|---|---|
| Judge | `gpt-4` |
| Prompt hash | n/a |
| Task | mt-bench-pairwise — pairwise, labels A, B, tie |
| Items | 1814 with human labels (1814 scored by the judge) |
| Human annotators | 65 (1.85 labels per item) |
| Date | 2026-11-06 (judge-calibrate 0.1.0) |

## Verdict: ⚠️ **USE WITH CAUTION**

> **Cohen's κ = 0.51 [0.48, 0.54]** (95% CI, n = 1814) · human ceiling (human vs other humans) **0.51 [0.47, 0.55]**, judge vs the same pool **0.49 [0.44, 0.52]**

Cohen's κ = 0.51 [0.48, 0.54] is between 0.4 and 0.6 (bands: < 0.4 unreliable, ≥ 0.6 reliable). Humans agree no better with each other (0.51 [0.47, 0.55]), so the limit may be the task or its labels rather than the judge.

**Recommendation:** The judge is about as good as another annotator on this task, but neither is precise: compare aggregates rather than single verdicts, and tighten the rubric if you need more.

## Agreement with humans

| Metric | Value [95% CI] | n |
|---|---|---|
| Exact agreement vs majority human | 0.68 [0.66, 0.71] | 1814 |
| Cohen's κ vs majority human ★ | 0.51 [0.48, 0.54] | 1814 |
| Krippendorff's α (judge, majority human) | 0.51 [0.48, 0.54] | 1814 |

★ headline metric used for the verdict.

Notes: 202 items had a tied human majority (tie-break: Most frequent label; ties -> first tied label in `labels` order (nominal) or lower median of the tied labels (ordinal)).

### Human ceiling

| Comparison | Value [95% CI] |
|---|---|
| Human vs other humans, leave-one-annotator-out, item-weighted (Cohen's κ) | 0.51 [0.47, 0.55] |
| Judge vs the same remaining pool (Cohen's κ) | 0.49 [0.44, 0.52] |
| Judge − human (paired) | -0.03 [-0.07, +0.02] |
| Pairwise human–human Cohen's κ, overlap-weighted (93 pairs) | 0.44 [0.37, 0.49] |
| Krippendorff's α, human pool (items the judge scored) | 0.48 [0.45, 0.52] |
| α with one human label per item swapped for the judge's | 0.48 [0.45, 0.52] |
| α drop when the judge replaces a human | +0.00 [-0.03, +0.03] |

Swapping a human for the judge does not lower α: on this data the judge behaves like another annotator.

### Confusion matrix (rows: majority human label, columns: judge)

| human \ judge | A | B | tie |
|---|---|---|---|
| **A** | 569 | 97 | 137 |
| **B** | 69 | 475 | 117 |
| **tie** | 76 | 78 | 196 |

| Class | Precision | Recall | Support (human) |
|---|---|---|---|
| A | 0.80 | 0.71 | 803 |
| B | 0.73 | 0.72 | 661 |
| tie | 0.44 | 0.56 | 350 |

## Bias probes

| Probe | Status | Headline | Value [95% CI] | Recommendation |
|---|---|---|---|---|
| Self-preference (offline) | ⚠️ WARN | self-preference gap | +0.17 [+0.09, +0.24] | Use a judge from a different model family than the systems being compared, or a panel of judges from several families. |

- **Self-preference (offline)** (1814 items): On pairs without its own family the judge amplifies human preference ×1.15; beyond that, it favours 'gpt-4' by +0.17 [+0.09, +0.24] on the −1..1 preference scale (p = 0.001; unadjusted +0.24).

Live probes not run (they need a judge: `judgecal probe ...`).

## Where the judge is worst (top 3 slices)

Error metric: error rate (1 − exact agreement with majority human).

| Slice | n | Error [95% CI] | Exact agreement | κ in slice |
|---|---|---|---|---|
| human_label = tie | 350 | 0.44 [0.39, 0.49] | 56.0% | n/a |
| generator = claude-v1 | 480 | 0.36 [0.32, 0.41] | 64.0% | 0.41 |
| generator = gpt-3.5-turbo | 408 | 0.35 [0.31, 0.40] | 64.7% | 0.43 |

## Cost and latency

| Source | Calls | Unparseable | Tokens | Latency |
|---|---|---|---|---|
| Offline judge outputs | 2,400 | 0 | n/a | n/a |

## Thresholds, templates and limitations

- **Verdict bands** (headline metric): < 0.4 → UNRELIABLE; 0.4–0.6 → USE WITH CAUTION; ≥ 0.6 and leave-one-out judge agreement ≥ the lower CI bound of the human ceiling → RELIABLE.
- **Statistics:** 95% percentile bootstrap CIs, 2,000 resamples of *items* (all labels of an item move together), seed 0. κ is quadratic-weighted for ordinal labels; α uses the ordinal metric for ordinal labels, nominal otherwise.
- **Majority label:** Most frequent label; ties -> first tied label in `labels` order (nominal) or lower median of the tied labels (ordinal).
- **Judge runs:** `first` run used per item.
- **Replacement test:** an α drop within 0.05 counts as negligible.

**Limitations**

- Human labels are treated as ground truth; if the annotators share a bias, so will this assessment.
- Verbosity padding is assumed to be content-neutral (templates listed above); a judge may legitimately penalise some of it, which would read as a negative verbosity bias.
- Small samples give wide confidence intervals; read the CI, not just the point estimate. Probes run on a sample of items to control cost.
- Bootstrap CIs resample items and assume items are independent; repeated prompts or near-duplicates make the intervals too narrow.
- The cross-lingual probe (when run) relies on the supplied translations being faithful; a bad translation reads as judge inconsistency.
- The verdict covers this task, prompt and data distribution only; re-check after changing any of them.
