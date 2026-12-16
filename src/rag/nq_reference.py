"""BART conventions for the released RAG-Sequence implementation."""

import torch

from .generation import BartGenerator

SOURCE_LENGTH = 128
TARGET_LENGTH = 25
TEST_LENGTH = 50


def question_text(encoder, questions):
    tokens = encoder.tokenizer(
        list(questions),
        padding=True,
        truncation=True,
        max_length=SOURCE_LENGTH,
        return_tensors="pt",
    )
    text = encoder.tokenizer.batch_decode(tokens.input_ids, skip_special_tokens=True)
    return tokens.to(encoder.device), text


def target_ids(tokenizer, answers, device):
    # The legacy slow BartTokenizer used add_prefix_space=True per target.
    text = [a if a.startswith(" ") else " " + a for a in answers]
    return tokenizer(
        text_target=text,
        padding=True,
        truncation=True,
        max_length=TARGET_LENGTH,
        return_tensors="pt",
    ).input_ids.to(device)


def next_token_scores(logits, ids, pad, exclude_bos=False, bos=0):
    """Score a decoder prefix against its next tokens, keeping EOS."""
    labels = ids[:, 1:]
    mask = labels.ne(pad)
    if exclude_bos:
        mask[:, 0] &= labels[:, 0].ne(bos)
    logp = logits[:, :-1].float().log_softmax(-1)
    chosen = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return chosen.masked_fill(~mask, 0).sum(-1)


class NQGenerator(BartGenerator):
    def __init__(self, device):
        super().__init__(device)
        # The nested generator in facebook/rag-sequence-nq differs from bart-large.
        self.model.config.activation_dropout = 0.0
        for layer in (
            *self.model.model.encoder.layers,
            *self.model.model.decoder.layers,
        ):
            layer.activation_dropout = 0.0

    @torch.inference_mode()
    def score_candidates(self, question, passages, max_length=TEST_LENGTH):
        inputs = self.context_inputs(question, passages)
        encoded = self.model.get_encoder()(**inputs)
        context = {"encoder_outputs": encoded, "attention_mask": inputs.attention_mask}
        generated = self.model.generate(
            **context,
            early_stopping=False,
            min_length=1,
            max_length=max_length,
            num_beams=1,
            do_sample=False,
            forced_bos_token_id=None,
            forced_eos_token_id=None,
            bad_words_ids=[[0, 0]],
            use_cache=True,
        )
        exclude_bos = generated[:, 1].eq(self.tokenizer.bos_token_id).all().item()
        unique = dict.fromkeys(map(tuple, generated.tolist()))
        texts, scores = [], []
        for candidate in unique:
            ids = generated.new_tensor(candidate).expand(len(passages), -1)
            logits = self.model(
                **context, decoder_input_ids=ids, use_cache=False
            ).logits
            scores.append(
                next_token_scores(logits, ids, self.tokenizer.pad_token_id, exclude_bos)
            )
            texts.append(
                self.tokenizer.decode(candidate, skip_special_tokens=True).strip()
            )
        return texts, torch.stack(scores)
