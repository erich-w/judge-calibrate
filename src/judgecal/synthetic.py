"""Deterministic synthetic datasets for the offline demo and the tests.

Items are short, templated question/answer pairs with a hidden quality score. Several simulated
human annotators label them with their own bias and noise (and some missing labels), which gives
a realistic, imperfect human ceiling. Response length is drawn independently of quality, so a
judge that rewards length is biased rather than right.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from judgecal.config import TaskConfig
from judgecal.data import Dataset, HumanLabel, Item

TOPICS: tuple[tuple[str, str], ...] = (
    ("photosynthesis", "science"),
    ("plate tectonics", "science"),
    ("the water cycle", "science"),
    ("black holes", "science"),
    ("vaccines", "science"),
    ("the French Revolution", "history"),
    ("the printing press", "history"),
    ("the Silk Road", "history"),
    ("the Cold War", "history"),
    ("binary search", "computing"),
    ("hash tables", "computing"),
    ("public-key cryptography", "computing"),
    ("garbage collection", "computing"),
    ("compound interest", "finance"),
    ("inflation", "finance"),
    ("index funds", "finance"),
)

QUESTIONS = (
    "Explain {t} to a curious high-school student.",
    "What is the single most important idea behind {t}?",
    "Give a short, accurate overview of {t}.",
    "What do people most often misunderstand about {t}?",
)

GOOD = (
    "The core idea of {t} is easiest to see through a concrete example.",
    "A precise way to put it: {t} follows from a small number of well-understood principles.",
    "Experts usually describe {t} in terms of cause and effect, which is the right framing here.",
    "One common misconception is worth correcting, because it changes how {t} is understood.",
    "The evidence for this account of {t} is strong and comes from several independent sources.",
    "In practice, this matters because {t} shows up in many everyday situations.",
)
BAD = (
    "{t} is a thing that happens sometimes and is quite complicated.",
    "Many people have different opinions about {t}, so it is hard to say.",
    "Basically {t} is just how stuff works in general.",
    "{t} was invented a long time ago by someone important.",
    "It depends on many factors, and {t} is different for everyone.",
    "There is a lot to say about {t} but it is mostly common sense.",
)

GENERATORS: tuple[tuple[str, float], ...] = (
    ("alpha-large", 0.68),
    ("alpha-small", 0.50),
    ("beta-70b", 0.60),
    ("gamma-7b", 0.40),
)

CATEGORIES = ("accurate", "hallucination", "off_topic", "refusal")


def _response(rng: np.random.Generator, topic: str, quality: float) -> str:
    n_sent = int(rng.integers(2, 8))  # length independent of quality
    sentences = []
    for _ in range(n_sent):
        pool = GOOD if rng.random() < quality else BAD
        sentences.append(pool[int(rng.integers(len(pool)))].format(t=topic))
    text = " ".join(sentences)
    return text[0].upper() + text[1:]


def synthetic_task(
    label_type: Literal["binary", "categorical", "ordinal", "pairwise"],
) -> TaskConfig:
    if label_type == "ordinal":
        return TaskConfig(label_type="ordinal", labels=(1, 2, 3, 4, 5), name="answer-quality-1to5")
    if label_type == "binary":
        return TaskConfig(
            label_type="binary",
            labels=("fail", "pass"),
            positive_label="pass",
            name="answer-pass-fail",
        )
    if label_type == "categorical":
        return TaskConfig(label_type="categorical", labels=CATEGORIES, name="answer-category")
    return TaskConfig(label_type="pairwise", labels=("A", "B", "tie"), name="pairwise-preference")


def make_synthetic_dataset(
    label_type: Literal["binary", "categorical", "ordinal", "pairwise"] = "ordinal",
    *,
    n_items: int = 300,
    n_annotators: int = 3,
    annotator_noise: float = 0.55,
    missing_rate: float = 0.1,
    seed: int = 0,
) -> Dataset:
    """Build a deterministic dataset with ``n_annotators`` imperfect human annotators."""
    rng = np.random.default_rng(seed)
    task = synthetic_task(label_type)
    items: dict[str, Item] = {}
    human: list[HumanLabel] = []
    annotator_bias = np.linspace(-0.3, 0.3, n_annotators) if n_annotators > 1 else np.zeros(1)
    annotators = [f"h{a + 1}" for a in range(n_annotators)]

    for i in range(n_items):
        topic, domain = TOPICS[int(rng.integers(len(TOPICS)))]
        prompt = QUESTIONS[int(rng.integers(len(QUESTIONS)))].format(t=topic)
        gen, mean_q = GENERATORS[int(rng.integers(len(GENERATORS)))]
        quality = float(np.clip(rng.normal(mean_q, 0.22), 0.0, 1.0))
        meta = {"domain": domain, "difficulty": "hard" if rng.random() < 0.35 else "easy"}
        item_id = f"{label_type[:3]}-{i:04d}"
        response = _response(rng, topic, quality)
        if label_type == "pairwise":
            gen_b, mean_qb = GENERATORS[int(rng.integers(len(GENERATORS)))]
            quality_b = float(np.clip(rng.normal(mean_qb, 0.22), 0.0, 1.0))
            item = Item(
                item_id, prompt, response, response_b=_response(rng, topic, quality_b),
                generator=gen, generator_b=gen_b, meta=meta,
            )  # fmt: skip
        else:
            quality_b = 0.0
            item = Item(item_id, prompt, response, generator=gen, meta=meta)
        items[item_id] = item
        category = (
            CATEGORIES[0] if quality > 0.5 else CATEGORIES[int(rng.integers(1, len(CATEGORIES)))]
        )

        labelled = [a for a in range(n_annotators) if rng.random() >= missing_rate]
        if not labelled:
            labelled = [int(rng.integers(n_annotators))]
        for a in labelled:
            noise = rng.normal(0.0, annotator_noise)
            bias = float(annotator_bias[a])
            if label_type == "ordinal":
                score = 1 + 4 * quality + bias + noise
                label = str(int(np.clip(np.rint(score), 1, 5)))
            elif label_type == "binary":
                label = "pass" if quality + (bias + noise) / 4 > 0.5 else "fail"
            elif label_type == "categorical":
                label = (
                    category
                    if rng.random() < 0.85 - annotator_noise / 10
                    else CATEGORIES[int(rng.integers(len(CATEGORIES)))]
                )
            else:
                diff = quality - quality_b + noise / 4
                label = "A" if diff > 0.08 else "B" if diff < -0.08 else "tie"
            human.append(HumanLabel(item_id, annotators[a], label))
    return Dataset(task=task, items=items, human=human)
