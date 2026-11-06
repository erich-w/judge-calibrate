"""Task, agreement and probe configuration.

All thresholds live here (never as literals inside metric or probe code) so they can be printed
verbatim in the Judge Card.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

LabelType = Literal["binary", "categorical", "ordinal", "pairwise"]

PAIRWISE_A = "A"
PAIRWISE_B = "B"
PAIRWISE_TIE = "tie"
PAIRWISE_LABELS = (PAIRWISE_A, PAIRWISE_B, PAIRWISE_TIE)


def canonical_label(value: object) -> str:
    """Turn a label value from TOML/CSV/JSON into its canonical string form.

    Integral floats collapse to ints (``2.0`` -> ``"2"``) so that ``labels = [1, 2]`` in TOML
    matches ``"1"`` in a CSV file.
    """
    if isinstance(value, bool):
        raise ValueError(f"boolean labels are ambiguous; use strings or ints, got {value!r}")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError(f"label must be finite, got {value!r}")
        return str(int(value)) if value.is_integer() else repr(value)
    if isinstance(value, str):
        return value.strip()
    raise ValueError(f"unsupported label value {value!r}")


def _as_float(text: str) -> float | None:
    try:
        f = float(text)
    except ValueError:
        return None
    return f if math.isfinite(f) else None


class TaskConfig(BaseModel):
    """What is being judged: label type and the allowed labels.

    ``labels`` is the semantic order (low -> high for ordinal). ``display_labels`` only changes
    the order in which a prompt *presents* the scale; it is used by the scale-sensitivity probe.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    label_type: LabelType
    labels: tuple[str, ...] = ()
    positive_label: str | None = None
    display_labels: tuple[str, ...] | None = None
    name: str = "task"
    criterion: str = Field(
        default="overall quality: correctness, helpfulness and relevance to the prompt",
        description="What the judge is asked to assess; inserted into default prompts.",
    )

    @field_validator("labels", "display_labels", mode="before")
    @classmethod
    def _canon_labels(cls, v: Any) -> Any:
        if v is None:
            return v
        if isinstance(v, (str, bytes)):
            raise ValueError("labels must be a list")
        return tuple(canonical_label(x) for x in v)

    @field_validator("positive_label", mode="before")
    @classmethod
    def _canon_positive(cls, v: Any) -> Any:
        return None if v is None else canonical_label(v)

    @model_validator(mode="after")
    def _check(self) -> TaskConfig:
        labels = self.labels
        if self.label_type == "pairwise" and not labels:
            object.__setattr__(self, "labels", PAIRWISE_LABELS)
            labels = PAIRWISE_LABELS
        if len(labels) < 2:
            raise ValueError("need at least two labels")
        if len(set(labels)) != len(labels):
            raise ValueError(f"labels must be unique, got {list(labels)}")
        if any(lbl == "" for lbl in labels):
            raise ValueError("labels must be non-empty")
        if self.label_type == "binary":
            if len(labels) != 2:
                raise ValueError(f"binary tasks need exactly two labels, got {list(labels)}")
            if self.positive_label is None:
                object.__setattr__(self, "positive_label", labels[-1])
            elif self.positive_label not in labels:
                raise ValueError(f"positive_label {self.positive_label!r} not in labels")
        elif self.positive_label is not None:
            raise ValueError("positive_label is only valid for binary tasks")
        if self.label_type == "pairwise":
            if set(labels) - set(PAIRWISE_LABELS) or not {PAIRWISE_A, PAIRWISE_B} <= set(labels):
                raise ValueError(
                    f"pairwise labels must be ['A', 'B'] or ['A', 'B', 'tie'], got {list(labels)}"
                )
        if self.display_labels is not None and sorted(self.display_labels) != sorted(labels):
            raise ValueError("display_labels must be a permutation of labels")
        return self

    # -- helpers -------------------------------------------------------------------------------

    @property
    def k(self) -> int:
        return len(self.labels)

    @property
    def is_ordinal(self) -> bool:
        return self.label_type == "ordinal"

    @property
    def shown_labels(self) -> tuple[str, ...]:
        """Labels in the order a prompt should present them."""
        return self.display_labels if self.display_labels is not None else self.labels

    @property
    def is_numeric(self) -> bool:
        return all(_as_float(lbl) is not None for lbl in self.labels)

    @property
    def has_tie(self) -> bool:
        return self.label_type == "pairwise" and PAIRWISE_TIE in self.labels

    def index(self, label: str) -> int:
        return self.labels.index(label)

    def numeric_values(self) -> tuple[float, ...]:
        """Numeric value per label: the number itself if all labels are numeric, else the rank.

        Only meaningful for ordinal tasks (used for correlation and mean signed error).
        """
        if self.is_numeric:
            return tuple(float(lbl) for lbl in self.labels)
        return tuple(float(i) for i in range(self.k))

    def canonicalize(self, raw: object) -> str | None:
        """Map a raw label to one of ``labels``; ``None`` if it does not match any.

        Matching order: exact string, case-insensitive string, numeric equality.
        """
        try:
            text = canonical_label(raw)
        except ValueError:
            return None
        if text in self.labels:
            return text
        lowered = [lbl for lbl in self.labels if lbl.lower() == text.lower()]
        if len(lowered) == 1:
            return lowered[0]
        f = _as_float(text)
        if f is not None:
            for lbl in self.labels:
                g = _as_float(lbl)
                if g is not None and g == f:
                    return lbl
        return None

    def with_display(self, display: tuple[str, ...] | None) -> TaskConfig:
        return self.model_copy(update={"display_labels": display})


class AgreementConfig(BaseModel):
    """Settings and verdict bands for the offline agreement analysis."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    n_bootstrap: int = Field(2000, ge=0, description="Bootstrap resamples (items) for every CI.")
    seed: int = 0
    ci_level: float = Field(0.95, gt=0, lt=1)
    unreliable_below: float = Field(0.4, description="Headline < this -> UNRELIABLE.")
    reliable_at: float = Field(
        0.6, description="Headline >= this (and within the human-ceiling CI) -> RELIABLE."
    )
    headline: Literal["kappa", "alpha"] = Field(
        "kappa",
        description="kappa = Cohen's kappa (quadratic-weighted for ordinal) vs majority human; "
        "alpha = Krippendorff's alpha (judge, majority human).",
    )
    judge_aggregation: Literal["first", "majority"] = Field(
        "first",
        description="How to collapse repeated judge runs per item: lowest run index, or majority.",
    )
    replacement_margin: float = Field(
        0.05,
        description="Alpha drop treated as negligible when the judge replaces a human: CI upper "
        "bound below this -> behaves like an annotator; CI lower bound above -> does not.",
    )
    min_slice_size: int = Field(10, ge=1)
    max_slice_values: int = Field(20, ge=1, description="Ignore meta fields with more values.")
    top_slices: int = Field(3, ge=1)
    min_overlap: int = Field(
        5, ge=1, description="Minimum shared items for a human-human or leave-one-out comparison."
    )

    @model_validator(mode="after")
    def _bands(self) -> AgreementConfig:
        if self.unreliable_below > self.reliable_at:
            raise ValueError("unreliable_below must be <= reliable_at")
        return self


class ProbeConfig(BaseModel):
    """Sample size, statistics settings and PASS/WARN/FAIL thresholds for the bias probes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sample_size: int = Field(100, ge=1, description="Items per probe (controls cost).")
    seed: int = 0
    n_bootstrap: int = Field(2000, ge=0)
    ci_level: float = Field(0.95, gt=0, lt=1)
    significance: float = Field(
        0.05, gt=0, lt=1, description="Shift-type effects only WARN/FAIL when p < this."
    )

    position_flip_warn: float = 0.10
    position_flip_fail: float = 0.20

    verbosity_templates: tuple[str, ...] = ("restate", "summary", "fluff")
    verbosity_shift_warn: float = Field(
        0.10, description="Mean shift (label points for ordinal; rate for binary/pairwise)."
    )
    verbosity_shift_fail: float = 0.25

    stability_runs: int = Field(5, ge=2)
    stability_disagree_warn: float = Field(
        0.10, description="Share of items with any disagreement."
    )
    stability_disagree_fail: float = 0.25

    scale_rho_warn: float = Field(
        0.90, description="Spearman rho between scale versions below this."
    )
    scale_rho_fail: float = 0.75
    scale_shift_warn: float = Field(0.25, description="Mean shift in original label points.")
    scale_shift_fail: float = 0.50

    judge_family: str | None = Field(
        None, description="Substring identifying the judge's own model family in `generator`."
    )
    self_pref_gap_warn: float = 0.10
    self_pref_gap_fail: float = 0.25

    languages: tuple[str, ...] = ("zh", "id")
    crosslingual_shift_warn: float = 0.25
    crosslingual_shift_fail: float = 0.50

    @model_validator(mode="after")
    def _ordering(self) -> ProbeConfig:
        pairs = [
            ("position_flip", self.position_flip_warn, self.position_flip_fail),
            ("verbosity_shift", self.verbosity_shift_warn, self.verbosity_shift_fail),
            ("stability_disagree", self.stability_disagree_warn, self.stability_disagree_fail),
            ("scale_shift", self.scale_shift_warn, self.scale_shift_fail),
            ("self_pref_gap", self.self_pref_gap_warn, self.self_pref_gap_fail),
            ("crosslingual_shift", self.crosslingual_shift_warn, self.crosslingual_shift_fail),
        ]
        for name, warn, fail in pairs:
            if warn > fail:
                raise ValueError(f"{name}_warn must be <= {name}_fail")
        if self.scale_rho_fail > self.scale_rho_warn:
            raise ValueError("scale_rho_fail must be <= scale_rho_warn")
        return self
