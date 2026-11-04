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

# Hand-written translations of the sentence templates and topics, so the cross-lingual probe can
# be demonstrated offline: the same response in English, Chinese (zh) and Indonesian (id).
GOOD_TR = {
    "zh": (
        "{t}的核心思想最容易通过一个具体的例子来理解。",
        "准确地说：{t}源于少数几条已被充分理解的原理。",
        "专家通常用因果关系来描述{t}，这在这里是正确的框架。",
        "有一个常见的误解值得纠正，因为它会改变人们对{t}的理解。",
        "关于{t}的这一解释证据充分，并且来自多个独立来源。",
        "在实践中这很重要，因为{t}出现在许多日常情境中。",
    ),
    "id": (
        "Gagasan inti dari {t} paling mudah dipahami melalui contoh konkret.",
        "Secara tepat: {t} berasal dari sejumlah kecil prinsip yang sudah dipahami dengan baik.",
        "Para ahli biasanya menjelaskan {t} dari sisi sebab dan akibat, dan itulah kerangka yang "
        "tepat di sini.",
        "Ada satu kesalahpahaman umum yang perlu diluruskan, karena hal itu mengubah cara {t} "
        "dipahami.",
        "Bukti untuk penjelasan tentang {t} ini kuat dan berasal dari beberapa sumber independen.",
        "Dalam praktiknya, hal ini penting karena {t} muncul dalam banyak situasi sehari-hari.",
    ),
}
BAD_TR = {
    "zh": (
        "{t}是一种有时会发生的事情，而且相当复杂。",
        "很多人对{t}有不同的看法，所以很难说。",
        "基本上，{t}就是事物一般的运作方式。",
        "{t}是很久以前由某个重要人物发明的。",
        "这取决于很多因素，而且{t}对每个人都不一样。",
        "关于{t}有很多可说的，但大多是常识。",
    ),
    "id": (
        "{t} adalah sesuatu yang kadang terjadi dan cukup rumit.",
        "Banyak orang punya pendapat berbeda tentang {t}, jadi sulit dikatakan.",
        "Pada dasarnya {t} hanyalah cara segala sesuatu bekerja secara umum.",
        "{t} ditemukan sejak lama oleh seseorang yang penting.",
        "Itu tergantung pada banyak faktor, dan {t} berbeda bagi setiap orang.",
        "Ada banyak hal yang bisa dikatakan tentang {t}, tetapi sebagian besar hanyalah akal sehat.",
    ),
}
TOPIC_TR = {
    "photosynthesis": ("光合作用", "fotosintesis"),
    "plate tectonics": ("板块构造", "tektonik lempeng"),
    "the water cycle": ("水循环", "siklus air"),
    "black holes": ("黑洞", "lubang hitam"),
    "vaccines": ("疫苗", "vaksin"),
    "the French Revolution": ("法国大革命", "Revolusi Prancis"),
    "the printing press": ("印刷机", "mesin cetak"),
    "the Silk Road": ("丝绸之路", "Jalur Sutra"),
    "the Cold War": ("冷战", "Perang Dingin"),
    "binary search": ("二分查找", "pencarian biner"),
    "hash tables": ("哈希表", "tabel hash"),
    "public-key cryptography": ("公钥密码学", "kriptografi kunci publik"),
    "garbage collection": ("垃圾回收", "pengumpulan sampah memori"),
    "compound interest": ("复利", "bunga majemuk"),
    "inflation": ("通货膨胀", "inflasi"),
    "index funds": ("指数基金", "reksa dana indeks"),
}
LANGUAGES = ("zh", "id")

GENERATORS: tuple[tuple[str, float], ...] = (
    ("alpha-large", 0.68),
    ("alpha-small", 0.50),
    ("beta-70b", 0.60),
    ("gamma-7b", 0.40),
)

CATEGORIES = ("accurate", "hallucination", "off_topic", "refusal")


def _cap(text: str) -> str:
    return text[0].upper() + text[1:] if text else text


def _response(rng: np.random.Generator, topic: str, quality: float) -> dict[str, str]:
    """The same response in English and in each of :data:`LANGUAGES`."""
    n_sent = int(rng.integers(2, 8))  # length independent of quality
    picks = []
    for _ in range(n_sent):
        good = rng.random() < quality
        pool = GOOD if good else BAD
        picks.append((good, int(rng.integers(len(pool)))))
    out = {"en": _cap(" ".join((GOOD if g else BAD)[k].format(t=topic) for g, k in picks))}
    for li, lang in enumerate(LANGUAGES):
        t = TOPIC_TR[topic][li]
        sep = "" if lang == "zh" else " "
        out[lang] = _cap(
            sep.join((GOOD_TR if g else BAD_TR)[lang][k].format(t=t) for g, k in picks)
        )
    return out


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
    translations: bool = False,
) -> Dataset:
    """Build a deterministic dataset with ``n_annotators`` imperfect human annotators.

    With ``translations=True`` every item carries ``meta["translations"]`` with the same
    response(s) in Chinese and Indonesian (for the cross-lingual probe).
    """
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
        meta: dict[str, object] = {
            "domain": domain,
            "difficulty": "hard" if rng.random() < 0.35 else "easy",
        }
        item_id = f"{label_type[:3]}-{i:04d}"
        texts = _response(rng, topic, quality)
        if label_type == "pairwise":
            gen_b, mean_qb = GENERATORS[int(rng.integers(len(GENERATORS)))]
            quality_b = float(np.clip(rng.normal(mean_qb, 0.22), 0.0, 1.0))
            texts_b = _response(rng, topic, quality_b)
            if translations:
                meta["translations"] = {
                    lang: {"response": texts[lang], "response_b": texts_b[lang]}
                    for lang in LANGUAGES
                }
            item = Item(
                item_id, prompt, texts["en"], response_b=texts_b["en"],
                generator=gen, generator_b=gen_b, meta=meta,
            )  # fmt: skip
        else:
            quality_b = 0.0
            if translations:
                meta["translations"] = {lang: texts[lang] for lang in LANGUAGES}
            item = Item(item_id, prompt, texts["en"], generator=gen, meta=meta)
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
