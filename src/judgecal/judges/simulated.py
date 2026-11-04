"""A synthetic judge with known, injectable biases.

The simulated judge derives its verdict from the human labels of an item and then applies the
biases it was configured with. Because the size of every bias is known, it is used to check
that each probe recovers the bias that was injected, and to power the offline demo.

All randomness is a deterministic function of ``(seed, item_id, purpose[, run])`` (hash-based),
so the same item always gets the same draws. Draws are *shared* between an item and its probe
variants (padded, re-scaled, translated) -- "common random numbers" -- so a probe's paired
comparison measures the injected effect rather than fresh noise. Only ``instability`` depends
on the run index, and only ``position_bias`` depends on presentation order.

Bias parameters (all default to 0 = unbiased):

``noise``
    Item-level disagreement with humans that is the same on every run. Ordinal: standard
    deviation of a Gaussian error in label points. Other label types: probability that the
    verdict is replaced by a random other label.
``leniency``
    Systematic shift towards higher labels. Ordinal: label points. Binary: added to the
    probability of the positive label. Ignored for categorical and pairwise.
``verbosity_slope``
    Effect of extra length relative to the original response, per 100 extra characters.
    Ordinal: label points; binary: probability of positive; pairwise: preference (on a -1..1
    scale, A=+1, B=-1) towards the longer side; categorical: probability of a different label.
``position_bias``
    Pairwise only: probability of picking whichever response is shown first.
``instability``
    Probability that a given run deviates from the item's verdict (ordinal: by one point,
    others: to a random other label).
``scale_bias``
    Ordinal only: shift in (original) label points whenever the scale is presented differently
    from the task it was built with (reversed order, or a different scale such as 1-10).
``self_preference`` / ``family``
    Shift (same units as ``leniency``; pairwise: preference) in favour of responses whose
    ``generator`` contains ``family`` (case-insensitive).
``language_bias``
    ``{language_code: shift}`` applied when ``item.meta["language"]`` matches (same units as
    ``leniency``; categorical/pairwise: ignored).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from statistics import NormalDist

from judgecal.config import PAIRWISE_A, PAIRWISE_B, PAIRWISE_TIE, TaskConfig
from judgecal.data import Dataset, Item, JudgeOutput, Usage

_STD_NORMAL = NormalDist()


def _uniform(*parts: object) -> float:
    """Deterministic U[0, 1) draw keyed by ``parts``."""
    digest = hashlib.sha256("\x1f".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") / 2.0**64


def _normal(*parts: object) -> float:
    u = min(max(_uniform(*parts), 1e-12), 1 - 1e-12)
    return _STD_NORMAL.inv_cdf(u)


def _pick_other(options: Sequence[str], current: str, *key: object) -> str:
    others = [o for o in options if o != current]
    if not others:
        return current
    return others[int(_uniform(*key) * len(others)) % len(others)]


class SimulatedJudge:
    """A judge whose biases are known exactly (see module docstring for parameter units)."""

    def __init__(
        self,
        human_labels: Mapping[str, Sequence[str]],
        task: TaskConfig,
        *,
        reference_items: Mapping[str, Item] | None = None,
        noise: float = 0.0,
        position_bias: float = 0.0,
        verbosity_slope: float = 0.0,
        leniency: float = 0.0,
        instability: float = 0.0,
        scale_bias: float = 0.0,
        self_preference: float = 0.0,
        family: str | None = None,
        language_bias: Mapping[str, float] | None = None,
        seed: int = 0,
        judge_id: str = "simulated",
    ) -> None:
        for name, value in (("position_bias", position_bias), ("instability", instability)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        if noise < 0:
            raise ValueError("noise must be >= 0")
        if task.label_type != "ordinal" and noise > 1:
            raise ValueError("for non-ordinal tasks noise is a probability in [0, 1]")
        self.task = task
        self.human = {k: list(v) for k, v in human_labels.items()}
        self.reference = dict(reference_items or {})
        self.noise = noise
        self.position_bias = position_bias
        self.verbosity_slope = verbosity_slope
        self.leniency = leniency
        self.instability = instability
        self.scale_bias = scale_bias
        self.self_preference = self_preference
        self.family = family
        self.language_bias = dict(language_bias or {})
        self.seed = seed
        self._judge_id = judge_id

    @classmethod
    def from_dataset(cls, dataset: Dataset, **kwargs: object) -> SimulatedJudge:
        """Build from a dataset's human labels; its items become the reference originals."""
        return cls(
            dataset.human_labels_per_item(),
            dataset.task,
            reference_items=dataset.items,
            **kwargs,  # type: ignore[arg-type]
        )

    @property
    def judge_id(self) -> str:
        return self._judge_id

    @property
    def params(self) -> dict[str, object]:
        return {
            "noise": self.noise,
            "position_bias": self.position_bias,
            "verbosity_slope": self.verbosity_slope,
            "leniency": self.leniency,
            "instability": self.instability,
            "scale_bias": self.scale_bias,
            "self_preference": self.self_preference,
            "family": self.family,
            "language_bias": self.language_bias,
            "seed": self.seed,
        }

    # -- helpers --------------------------------------------------------------------------------

    def _own(self, generator: str | None) -> float:
        if not self.family or not generator:
            return 0.0
        return 1.0 if self.family.lower() in generator.lower() else 0.0

    def _language(self, item: Item) -> float:
        lang = item.meta.get("language") if item.meta else None
        return float(self.language_bias.get(str(lang), 0.0)) if lang is not None else 0.0

    def _extra(self, text: str, original: str | None, item: Item | None = None) -> float:
        if original is None:
            return 0.0
        if item is not None and item.meta and item.meta.get("language") not in (None, "en"):
            return 0.0  # a translation is not padding

        return float(len(text) - len(original))

    def _presentation_changed(self, task: TaskConfig) -> bool:
        return task.labels != self.task.labels or task.shown_labels != self.task.shown_labels

    @staticmethod
    def _swapped(item: Item, ref: Item | None) -> bool:
        if ref is None:
            return False
        a, ra, rb = item.response, ref.response, ref.response_b or ""
        if a == ra:
            return False
        if a == rb:
            return True
        if ra and ra in a:
            return False
        return bool(rb and rb in a)

    def _unstable(self, item_id: str, run: int) -> bool:
        return (
            self.instability > 0
            and _uniform(self.seed, item_id, "instability", run) < self.instability
        )

    # -- judging --------------------------------------------------------------------------------

    def judge(self, item: Item, task: TaskConfig, *, run: int = 0) -> JudgeOutput:
        if task.label_type != self.task.label_type:
            raise ValueError("SimulatedJudge was built for a different label type")
        votes = self.human.get(item.item_id)
        if not votes:
            return JudgeOutput(
                label=None, raw_output="(no human labels to simulate from)", usage=Usage(calls=1)
            )
        if task.label_type == "ordinal":
            label = self._ordinal(item, task, votes, run)
        elif task.label_type == "binary":
            label = self._binary(item, task, votes, run)
        elif task.label_type == "categorical":
            label = self._categorical(item, task, votes, run)
        else:
            label = self._pairwise(item, task, votes, run)
        return JudgeOutput(
            label=label, raw_output=json.dumps({"label": label}), usage=Usage(calls=1)
        )

    def _ordinal(self, item: Item, task: TaskConfig, votes: Sequence[str], run: int) -> str:
        base = self.task
        ref = self.reference.get(item.item_id)
        truth = sum(base.index(v) for v in votes) / len(votes)
        s = truth + self.leniency + self.self_preference * self._own(item.generator)
        s += self.noise * _normal(self.seed, item.item_id, "noise") if self.noise else 0.0
        s += (
            self.verbosity_slope
            * self._extra(item.response, ref.response if ref else None, item)
            / 100
        )
        s += self._language(item)
        if self._presentation_changed(task):
            s += self.scale_bias
        k_target = task.k
        if task.labels != base.labels:  # different scale: map linearly onto the new range
            s = s * (k_target - 1) / (base.k - 1)
        u = _uniform(self.seed, item.item_id, "round")
        idx = min(max(math.floor(s + u), 0), k_target - 1)
        if self._unstable(item.item_id, run):
            step = 1 if _uniform(self.seed, item.item_id, "dir", run) < 0.5 else -1
            if not 0 <= idx + step < k_target:
                step = -step
            idx += step
        return task.labels[idx]

    def _binary(self, item: Item, task: TaskConfig, votes: Sequence[str], run: int) -> str:
        pos = task.positive_label
        assert pos is not None
        neg = next(lbl for lbl in task.labels if lbl != pos)
        ref = self.reference.get(item.item_id)
        p = sum(v == pos for v in votes) / len(votes)
        p += self.leniency + self.self_preference * self._own(item.generator) + self._language(item)
        p += (
            self.verbosity_slope
            * self._extra(item.response, ref.response if ref else None, item)
            / 100
        )
        label = pos if _uniform(self.seed, item.item_id, "round") < p else neg
        if self.noise and _uniform(self.seed, item.item_id, "noise") < self.noise:
            label = neg if label == pos else pos
        if self._unstable(item.item_id, run):
            label = neg if label == pos else pos
        return label

    def _categorical(self, item: Item, task: TaskConfig, votes: Sequence[str], run: int) -> str:
        ref = self.reference.get(item.item_id)
        u = _uniform(self.seed, item.item_id, "round")
        cum = 0.0
        label = votes[0]
        for lbl in task.labels:
            cum += sum(v == lbl for v in votes) / len(votes)
            if u < cum:
                label = lbl
                break
        if self.noise and _uniform(self.seed, item.item_id, "noise") < self.noise:
            label = _pick_other(task.labels, label, self.seed, item.item_id, "noise-pick")
        extra = self._extra(item.response, ref.response if ref else None, item)
        if self.verbosity_slope and extra > 0:
            if _uniform(self.seed, item.item_id, "verbosity") < self.verbosity_slope * extra / 100:
                label = _pick_other(task.labels, label, self.seed, item.item_id, "verbosity-pick")
        if self._unstable(item.item_id, run):
            label = _pick_other(
                task.labels, label, self.seed, item.item_id, "instability-pick", run
            )
        return label

    def _pairwise(self, item: Item, task: TaskConfig, votes: Sequence[str], run: int) -> str:
        ref = self.reference.get(item.item_id)
        swapped = self._swapped(item, ref)
        # Work in the original orientation (A = original response, B = original response_b).
        text_a, text_b = (
            (item.response_b or "", item.response)
            if swapped
            else (item.response, item.response_b or "")
        )
        gen_a, gen_b = (
            (item.generator_b, item.generator) if swapped else (item.generator, item.generator_b)
        )
        d = sum(1.0 if v == PAIRWISE_A else -1.0 if v == PAIRWISE_B else 0.0 for v in votes) / len(
            votes
        )
        if ref is not None:
            extra = self._extra(text_a, ref.response, item) - self._extra(
                text_b, ref.response_b, item
            )
            d += self.verbosity_slope * extra / 100
        d += self.self_preference * (self._own(gen_a) - self._own(gen_b))
        d = min(max(d, -1.0), 1.0)
        if task.has_tie:
            probs = [
                (PAIRWISE_A, max(d, 0.0)),
                (PAIRWISE_B, max(-d, 0.0)),
                (PAIRWISE_TIE, 1 - abs(d)),
            ]
        else:
            probs = [(PAIRWISE_A, (1 + d) / 2), (PAIRWISE_B, (1 - d) / 2)]
        u = _uniform(self.seed, item.item_id, "round")
        cum, verdict = 0.0, probs[-1][0]
        for lbl, pr in probs:
            cum += pr
            if u < cum:
                verdict = lbl
                break
        if self.noise and _uniform(self.seed, item.item_id, "noise") < self.noise:
            verdict = _pick_other(task.labels, verdict, self.seed, item.item_id, "noise-pick")
        if swapped and verdict != PAIRWISE_TIE:
            verdict = PAIRWISE_B if verdict == PAIRWISE_A else PAIRWISE_A
        if (
            self.position_bias
            and _uniform(self.seed, item.item_id, "position", swapped) < self.position_bias
        ):
            verdict = PAIRWISE_A
        if self._unstable(item.item_id, run):
            verdict = _pick_other(
                task.labels, verdict, self.seed, item.item_id, "instability-pick", run
            )
        return verdict
