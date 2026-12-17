"""Offline smoke tests; no pretrained weights or real datasets."""

from types import SimpleNamespace

import faiss
import numpy as np
import pytest
import torch

from experiments import squad_transfer as sq


def test_sampling():
    def article(i):
        qa = {
            "id": str(i),
            "question": f"Question {i}",
            "answers": [{"text": "answer"}],
        }
        return {
            "title": str(i),
            "paragraphs": [{"context": f"{i} " + "answer " * 115, "qas": [qa]}],
        }

    args = ([article(i) for i in range(16)], [article(19)], (5, 2, 1))
    rows, passages = sq.sample_data(*args)
    assert (rows, passages) == sq.sample_data(*args)
    assert len({x["id"] for group in rows.values() for x in group}) == 8
    assert len(passages) == 16
    assert max(len(p.text.split()) for p in passages) == 100


def test_paired_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(sq, "OUT", tmp_path)
    monkeypatch.setattr("src.rag.nq_reference.question_text", lambda _, q: (None, q))
    # Stand-ins for the GPU and the training loss exercise checkpoint handling.
    monkeypatch.setattr(torch.cuda, "get_rng_state", torch.get_rng_state)
    monkeypatch.setattr(torch.cuda, "set_rng_state", torch.set_rng_state)
    monkeypatch.setattr(sq, "loss_batch", lambda batch, r, g: g.model.weight.sum() * 0)
    monkeypatch.setattr(sq, "LR", 0.0)
    model = torch.nn.Linear(1, 1)
    encoder = torch.nn.Linear(1, 1).requires_grad_(False)
    r = object.__new__(sq.FrozenRetriever)
    r.device = torch.device("cpu")
    r.index = faiss.IndexFlatIP(1)
    r.index.add(np.arange(60, dtype=np.float32).reshape(60, 1))
    r.question_encoder = SimpleNamespace(
        encoder=encoder, encode=lambda q: torch.ones(1, 1)
    )
    r.passages = [sq.Passage("city", "London " * 60, f"p{i}:0") for i in range(60)]
    g = SimpleNamespace(
        model=model, score_candidates=lambda q, p: (["London"], torch.zeros(1, len(p)))
    )
    examples = [
        {
            "id": str(i),
            "question": "What city?",
            "answers": ["London"],
            "paragraph_id": "p59",
        }
        for i in range(250)
    ]
    rows = {"train": examples[:4], "test": examples, "validation": examples}
    before = sq.evaluate("before", examples, r, g, {})
    best = sq.fit(rows, r, g, {})
    assert best["epoch"] == 1
    assert len(sq.read(tmp_path / "curve.json")) == 2
    assert sq.fit(rows, r, g, {}) == best
    after = sq.evaluate("after", examples, r, g, {}, sq.MODES)
    sq.report(rows, before, after, best, {})
    table = sq.read(tmp_path / "results.json")["metrics"]
    assert len(table) == 8
    assert table[1]["paragraph_recall_percent"] == 100
    assert all(row["em_percent"] == 100 for row in table)
    g.score_candidates = None
    assert sq.evaluate("after", examples, r, g, {}, sq.MODES) == after
    with pytest.raises(ValueError, match="unpaired"):
        sq.evaluate("after", examples[::-1], r, g, {}, sq.MODES)
