import torch

from src.rag.sequence import marginal_log_probs


def test_rag_sequence_mixes_complete_answer_probabilities():
    doc_scores = torch.tensor([0.75, 0.25]).log()
    sequence_scores = torch.tensor([[0.20, 0.80], [0.40, 0.10]]).log()
    result = marginal_log_probs(doc_scores, sequence_scores).exp()
    torch.testing.assert_close(result, torch.tensor([0.350, 0.325]))