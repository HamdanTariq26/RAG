"""Combine generator sequence likelihoods with DPR passage probabilities."""

import torch


def marginal_log_probs(doc_scores: torch.Tensor, sequence_scores: torch.Tensor) -> torch.Tensor:
    log_weights = doc_scores.float().log_softmax(dim=-1)
    return torch.logsumexp(log_weights + sequence_scores.float(), dim=-1)


def answer_question(question, retriever, generator, k):
    passages, doc_scores = retriever.retrieve(question, k)
    answers, per_passage = generator.score_candidates(question, passages)
    scores = marginal_log_probs(doc_scores, per_passage)
    if not torch.isfinite(scores).all():
        raise RuntimeError("RAG-Sequence produced a non-finite score.")

    order = scores.argsort(descending=True).tolist()
    weights = doc_scores.float().softmax(dim=-1).tolist()
    return {
        "question": question,
        "answer": answers[order[0]],
        "passages": [
            {
                "title": passage.title, "text": passage.text, "weight": weight,
                **({"id": passage.id} if passage.id is not None else {}),
            }
            for passage, weight in zip(passages, weights)
        ],
        "candidates": [
            {
                "text": answers[index],
                "log_prob": scores[index].item(),
                "per_passage_log_probs": per_passage[index].tolist(),
            }
            for index in order
        ],
    }
