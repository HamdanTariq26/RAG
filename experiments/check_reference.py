"""Inference-only comparison with the public Transformers RAG-Sequence port."""

from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import BartTokenizer, RagRetriever, RagSequenceForGeneration

from experiments.full_nq import INDEX, K, loss_batch, splits
from src.rag.natural_questions import write_json
from src.rag.nq_reference import NQGenerator, question_text, target_ids
from src.rag.sequence import marginal_log_probs
from src.rag.wiki_index import WikiFaissRetriever


@torch.inference_mode()
def check():
    rows, hashes = splits()
    device = torch.device("cuda")
    r = WikiFaissRetriever(INDEX, device)
    g = NQGenerator(device)
    enc = r.question_encoder
    reference = RagSequenceForGeneration(
        question_encoder=enc.encoder, generator=g.model
    ).eval()
    batch = [(row["question"], row["answers"][0]) for row in rows["dev"][:2]]
    questions, answers = zip(*batch)
    tokens, decoded = question_text(enc, questions)
    query = enc.encoder(**tokens).pooler_output
    _, ids = r.index.search(query.cpu().numpy(), K)
    vectors = (
        torch.from_numpy(r.index.reconstruct_batch(ids.flatten()))
        .to(device)
        .view(len(batch), K, -1)
    )
    scores = torch.bmm(query.unsqueeze(1), vectors.transpose(1, 2)).squeeze(1)
    contexts = [
        g.context_inputs(q, [r.passages[j] for j in idx])
        for q, idx in zip(decoded, ids)
    ]
    labels = target_ids(g.tokenizer, answers, device)
    docs = [
        {
            "title": [r.passages[j].title for j in indices],
            "text": [r.passages[j].text for j in indices],
        }
        for indices in ids
    ]
    reader = SimpleNamespace(generator_tokenizer=g.tokenizer, config=reference.config)
    context_ids, masks = RagRetriever.postprocess_docs(
        reader, docs, decoded, " ", K, "pt"
    )
    torch.testing.assert_close(
        context_ids, torch.cat([c.input_ids.cpu() for c in contexts])
    )
    torch.testing.assert_close(
        masks, torch.cat([c.attention_mask.cpu() for c in contexts])
    )
    slow = BartTokenizer.from_pretrained(
        "facebook/bart-large", revision=g.model.config._commit_hash
    )
    gold = slow(
        list(answers),
        add_prefix_space=True,
        truncation=True,
        max_length=25,
        padding=True,
        return_tensors="pt",
    ).input_ids
    torch.testing.assert_close(gold, labels.cpu())
    expected = reference(
        context_input_ids=torch.cat([c.input_ids for c in contexts]),
        context_attention_mask=torch.cat([c.attention_mask for c in contexts]),
        doc_scores=scores,
        labels=labels,
        n_docs=K,
        reduce_loss=True,
    ).loss
    actual = loss_batch(batch, r, g)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    print("Frozen loss local / Transformers:", actual.item(), expected.item())
    print("Source fingerprints:", hashes)
    print("Verified passage count:", r.index.ntotal)
    expected_ids = reference.generate(
        context_input_ids=contexts[0].input_ids,
        context_attention_mask=contexts[0].attention_mask,
        doc_scores=scores[:1],
        n_docs=K,
        num_beams=1,
        min_length=1,
        max_length=25,
        bad_words_ids=[[0, 0]],
        early_stopping=False,
        forced_bos_token_id=None,
        forced_eos_token_id=None,
    )
    expected_text = g.tokenizer.decode(
        expected_ids[0], skip_special_tokens=True
    ).strip()
    answers, ll = g.score_candidates(
        decoded[0], [r.passages[j] for j in ids[0]], max_length=25
    )
    answer = answers[marginal_log_probs(scores[0], ll).argmax().item()]
    assert answer == expected_text, (answer, expected_text)
    passages, _ = r.retrieve(questions[0], 50)
    text, per = g.score_candidates(decoded[0], passages)
    assert per.shape == (len(text), 50) and torch.isfinite(per).all()
    print("Frozen candidate-by-document matrix:", list(per.shape))
    out = Path("data/audit")
    out.mkdir(parents=True, exist_ok=True)
    write_json(
        out / "frozen-check.json",
        {
            "sources": hashes,
            "context_tokens_match": True,
            "target_tokens_match": True,
            "dev_ids": [row["id"] for row in rows["dev"][:2]],
            "frozen_loss": actual.item(),
            "reference_loss": expected.item(),
            "prediction": answer,
            "reference_prediction": expected_text,
            "passage_count": r.index.ntotal,
            "score_shape": list(per.shape),
        },
    )


if __name__ == "__main__":
    check()
