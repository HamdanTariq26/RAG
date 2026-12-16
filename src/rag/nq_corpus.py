"""Build a shared Wikipedia passage pool from DPR's NQ training gold contexts."""

import gzip
import json
import random
from pathlib import Path

from .natural_questions import normalize_question

DPR_TRAIN_CONTEXTS_URL = (
    "https://dl.fbaipublicfiles.com/dpr/data/nq_gold_info/nq-train_gold_info.json.gz"
)
PASSAGE_WORDS = 100


def build_corpus(
    source: Path, training_questions: list[str], *, limit: int, seed: int,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    if limit < 1:
        raise ValueError("Passage limit must be positive.")
    questions = {normalize_question(question) for question in training_questions}
    with gzip.open(source, mode="rt", encoding="utf-8") as stream:
        records = json.load(stream)["data"]

    passages = {}
    matched = set()
    for record in records:
        title = " ".join(record["title"].split())
        words = record["context"].split()
        if not title or not words:
            continue
        keys = {normalize_question(record[field]) for field in ("question", "question_tokens")}
        matching_questions = keys & questions
        matched.update(matching_questions)

        for offset in range(0, len(words), PASSAGE_WORDS):
            text = " ".join(words[offset:offset + PASSAGE_WORDS])
            key = (title, text)
            passages[key] = bool(matching_questions) or passages.get(key, False)

    priority = [key for key, important in passages.items() if important]
    other = [key for key, important in passages.items() if not important]
    rng = random.Random(seed)
    selected = priority if len(priority) <= limit else rng.sample(priority, limit)
    priority_count = len(selected)
    selected = selected + rng.sample(other, min(limit - priority_count, len(other)))
    if not selected:
        raise ValueError("The training archive contained no usable passages.")
    rng.shuffle(selected)

    return [{"title": title, "text": text} for title, text in selected], {
        "training_questions_matched": len(matched),
        "priority_passages": priority_count,
        "available_unique_passages": len(passages),
    }
