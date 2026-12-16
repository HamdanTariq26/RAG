from types import SimpleNamespace

from src.rag.evaluation import exact_match, index_answer_matches, summarize_predictions


def test_answer_matches_require_full_tokens_and_use_all_aliases():
    examples = [
        {"id": "a", "answers": ["Ann", "Éva"]},
        {"id": "b", "answers": ["Eva"]},
        {"id": "c", "answers": ["New York"]},
    ]
    passages = [
        SimpleNamespace(id="1", text="Anna visited NEW YORK."),
        SimpleNamespace(id="2", text="E\u0301va, her friend, visited."),
        SimpleNamespace(id="3", text="The new, York-based shop opened."),
    ]
    assert index_answer_matches(examples, passages) == {"1": {"c"}, "2": {"a"}}
    assert exact_match("The Pacific Ocean!", ["Atlantic", "Pacific Ocean"])
    assert not exact_match("He crossed the Pacific Ocean.", ["Pacific Ocean"])


def test_summarize_predictions_uses_all_questions():
    rows = [
        {"corpus_coverage": True, "retrieval_hit": True, "exact_match": False},
        {"corpus_coverage": True, "retrieval_hit": False, "exact_match": True},
        {"corpus_coverage": False, "retrieval_hit": False, "exact_match": False},
        {"corpus_coverage": False, "retrieval_hit": False, "exact_match": False},
    ]
    metrics = summarize_predictions(rows)
    assert metrics["corpus_coverage"] == {"count": 2, "percent": 50.0}
    assert metrics["retrieval_hit"] == {"count": 1, "percent": 25.0}
    assert metrics["exact_match"] == {"count": 1, "percent": 25.0}
