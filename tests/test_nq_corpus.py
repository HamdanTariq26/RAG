import gzip
import json

from src.rag.nq_corpus import build_corpus


def test_build_corpus_prioritizes_training_context_and_deduplicates(tmp_path):
    def row(question, tokens, title, context):
        return {
            "question": question,
            "question_tokens": tokens,
            "title": title,
            "context": context,
        }

    source = tmp_path / "train.json.gz"
    words = " ".join(f"word{index}" for index in range(105))
    with gzip.open(source, "wt", encoding="utf-8") as stream:
        json.dump({"data": [
            row("Other question", "Other question", "Target", words),
            row("Who is it?", "WHO is it", "Target", words),
            row("Different", "Different", "Other", "Background passage."),
        ]}, stream)

    options = {"limit": 2, "seed": 42}
    corpus, stats = build_corpus(source, ["Who is it"], **options)
    assert (corpus, stats) == build_corpus(source, ["Who is it"], **options)
    assert [passage["title"] for passage in corpus] == ["Target", "Target"]
    assert sorted(len(passage["text"].split()) for passage in corpus) == [5, 100]
    assert stats == {
        "training_questions_matched": 1,
        "priority_passages": 2,
        "available_unique_passages": 3,
    }
