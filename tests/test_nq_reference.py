"""Unit fixtures for the released RAG loss. No optimizer or training calls."""

from types import SimpleNamespace

import pytest
import torch
from transformers import RagSequenceForGeneration

from src.rag.evaluation import token_f1
from src.rag.nq_reference import next_token_scores
from src.rag.sequence import marginal_log_probs


@pytest.mark.parametrize("rerank", [False, True])
def test_rag_loss_matches_transformers(rerank):
    cfg = SimpleNamespace(
        bos_token_id=0, generator=SimpleNamespace(bos_token_id=0, pad_token_id=1)
    )
    model = SimpleNamespace(config=cfg)
    ids = torch.tensor([[0, 4, 2, 1], [0, 7, 6, 2]])
    if rerank:
        ids = torch.cat([torch.full((2, 1), 2), ids], dim=1)
    rng = torch.Generator().manual_seed(19)
    logits = torch.randn(6, ids.shape[1], 12, generator=rng)
    scores = torch.randn(2, 3, generator=rng)
    expected = RagSequenceForGeneration.get_nll(
        model, logits, scores, ids, exclude_bos_score=rerank, n_docs=3
    )
    per = next_token_scores(logits, ids.repeat_interleave(3, 0), 1, rerank).view(2, 3)
    torch.testing.assert_close(-marginal_log_probs(scores, per), expected)


def test_f1_counts_duplicates_and_uses_best_alias():
    assert token_f1("the red red car", ["bus", "red car"]) == pytest.approx(0.8)
