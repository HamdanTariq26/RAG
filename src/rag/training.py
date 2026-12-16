"""Teacher-forced joint RAG-Sequence training against a fixed passage index."""

import torch

from .generation import sequence_log_likelihood
from .sequence import marginal_log_probs


def rag_sequence_loss(question, answer, retriever, generator, k):
    question_encoder = retriever.question_encoder
    query_inputs = question_encoder.tokenize(question)
    query = question_encoder.encoder(**query_inputs).pooler_output  # [1, D]
    _, indices = retriever.search(query, k)
    passages = [retriever.passages[index] for index in indices]
    vectors = torch.from_numpy(retriever.index.reconstruct_batch(indices)).to(query.device)

    # FAISS selects passage IDs. Re-score their fixed vectors to keep a gradient to the query.
    with torch.autocast(query.device.type, enabled=False):
        doc_scores = vectors.float() @ query[0].float()

    inputs = generator.context_inputs(question, passages)
    targets = generator.tokenizer(text_target=answer, return_tensors="pt").input_ids.to(query.device)
    targets = targets.expand(k, -1)
    decoder_ids = generator.model.prepare_decoder_input_ids_from_labels(labels=targets)
    logits = generator.model(**inputs, decoder_input_ids=decoder_ids, use_cache=False).logits
    sequence_scores = sequence_log_likelihood(logits, targets)
    return -marginal_log_probs(doc_scores, sequence_scores)
