"""Generate candidates and score them under every retrieved passage."""

import torch
from transformers import AutoTokenizer, BartForConditionalGeneration

from .retrieval import Passage

GENERATOR_MODEL = "facebook/bart-base"


class BartGenerator:
    def __init__(self, device: torch.device):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(GENERATOR_MODEL)
        self.model = BartForConditionalGeneration.from_pretrained(GENERATOR_MODEL)
        self.model.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def score_candidates(
        self, question: str, passages: list[Passage],
    ) -> tuple[list[str], torch.Tensor]:
        inputs = self.tokenizer(
            [f"{question} // {passage.title} / {passage.text}" for passage in passages],
            padding=True, truncation=True, max_length=192, return_tensors="pt",
        ).to(self.device)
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
            token_scores = logits.float().log_softmax(dim=-1)
            answer_scores = token_scores.gather(-1, targets.unsqueeze(-1)).squeeze(-1).sum(dim=-1)
            scores.append(answer_scores)  # One full sequence score per passage.
            texts.append(self.tokenizer.decode(candidate, skip_special_tokens=True).strip())
        return texts, torch.stack(scores)  # [candidates, passages]