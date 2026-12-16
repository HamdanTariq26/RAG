"""Generate candidates and score them under every retrieved passage."""

import torch
from transformers import AutoTokenizer, BartForConditionalGeneration

from .retrieval import Passage

GENERATOR_MODEL = "facebook/bart-large"
CONTEXT_FORMATS = ("reference", "pilot")


def sequence_log_likelihood(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    token_scores = logits.float().log_softmax(dim=-1)
    return token_scores.gather(-1, targets.unsqueeze(-1)).squeeze(-1).sum(dim=-1)


class BartGenerator:
    def __init__(
        self, device: torch.device, model_id: str = GENERATOR_MODEL, *,
        context_format: str = "reference",
    ):
        if context_format not in CONTEXT_FORMATS:
            raise ValueError(f"Unknown BART context format: {context_format}")
        self.context_format = context_format
        self.device = device
        revision = "cb48c1365bd826bd521f650dc2e0940aee54720c" if model_id == GENERATOR_MODEL else None
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = BartForConditionalGeneration.from_pretrained(model_id, revision=revision)
        self.model.to(device).eval().requires_grad_(False)

    def context_inputs(self, question: str, passages: list[Passage]):
        if self.context_format == "pilot":
            texts = [f"{question} // {passage.title} / {passage.text}" for passage in passages]
            padding = True
            max_length = 192
        else:
            # The released NQ RAG checkpoint prepends a space and strips
            # outer quotes from Wikipedia titles before tokenizing.
            texts = []
            for passage in passages:
                title = passage.title.removeprefix('"').removesuffix('"')
                text = f" {title} / {passage.text} // {question}"
                texts.append(text.replace("  ", " "))
            padding = "max_length"
            max_length = 300
        return self.tokenizer(
            texts, padding=padding, truncation=True, max_length=max_length, return_tensors="pt",
        ).to(self.device)

    @torch.inference_mode()
    def score_candidates(
        self, question: str, passages: list[Passage],
    ) -> tuple[list[str], torch.Tensor]:
        inputs = self.context_inputs(question, passages)
        encoded = self.model.get_encoder()(**inputs)
        context = {"encoder_outputs": encoded, "attention_mask": inputs.attention_mask}
        generated = self.model.generate(
            **context, max_new_tokens=24, num_beams=1, do_sample=False,
            early_stopping=False, suppress_tokens=[self.tokenizer.pad_token_id],
        )

        # Drop the decoder start token and padding. Keep generated BOS and EOS.
        candidates = dict.fromkeys(
            tuple(token for token in row if token != self.tokenizer.pad_token_id)
            for row in generated[:, 1:].tolist()
        )
        texts = []
        scores = []
        for candidate in candidates:
            targets = torch.tensor(candidate, device=self.device).expand(len(passages), -1)
            decoder_ids = self.model.prepare_decoder_input_ids_from_labels(labels=targets)
            logits = self.model(**context, decoder_input_ids=decoder_ids, use_cache=False).logits
            scores.append(sequence_log_likelihood(logits, targets))  # One score per passage.
            texts.append(self.tokenizer.decode(candidate, skip_special_tokens=True).strip())
        return texts, torch.stack(scores)  # [candidates, passages]