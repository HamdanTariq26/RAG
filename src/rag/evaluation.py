"""Exact Match and DPR-style answer containment for open-domain QA."""

import string
import unicodedata
from collections import defaultdict

import regex

ARTICLE = regex.compile(r"\b(?:a|an|the)\b")
PUNCTUATION = str.maketrans("", "", string.punctuation)
DPR_TOKEN = regex.compile(r"[\p{L}\p{N}\p{M}]+|[^\p{Z}\p{C}]", regex.IGNORECASE)


def normalize_answer(text: str) -> str:
    without_punctuation = text.lower().translate(PUNCTUATION)
    return " ".join(ARTICLE.sub(" ", without_punctuation).split())


def exact_match(prediction: str, answers: list[str]) -> bool:
    normalized = normalize_answer(prediction)
    return any(normalized == normalize_answer(answer) for answer in answers)


def answer_tokens(text: str) -> tuple[str, ...]:
    normalized = unicodedata.normalize("NFD", text)
    return tuple(token.lower() for token in DPR_TOKEN.findall(normalized))


def index_answer_matches(examples, passages) -> dict[str, set[str]]:
    """Map passage IDs to the questions whose answer aliases occur in their text."""
    aliases = defaultdict(set)
    for example in examples:
        for answer in example["answers"]:
            tokens = answer_tokens(answer)
            if tokens:
                aliases[tokens].add(example["id"])

    by_first_token = defaultdict(list)
    for tokens, question_ids in aliases.items():
        by_first_token[tokens[0]].append((tokens, question_ids))

    matches = {}
    for passage in passages:
        tokens = answer_tokens(passage.text)
        found = set()
        for position, token in enumerate(tokens):
            for alias, question_ids in by_first_token.get(token, ()):
                if tokens[position:position + len(alias)] == alias:
                    found.update(question_ids)
        if found:
            matches[passage.id] = found
    return matches


def summarize_predictions(predictions: list[dict]) -> dict:
    if not predictions:
        raise ValueError("Cannot summarize an empty evaluation.")
    count = len(predictions)
    return {
        key: {"count": hits, "percent": 100.0 * hits / count}
        for key in ("corpus_coverage", "retrieval_hit", "exact_match")
        for hits in [sum(row[key] for row in predictions)]
    }
