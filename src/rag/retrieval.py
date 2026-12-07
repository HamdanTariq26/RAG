"""Encode passages and retrieve by DPR inner product."""

from dataclasses import dataclass

import torch
from transformers import (
    DPRContextEncoder,
    DPRContextEncoderTokenizerFast,
    DPRQuestionEncoder,
    DPRQuestionEncoderTokenizerFast,
)

CONTEXT_MODEL = "facebook/dpr-ctx_encoder-single-nq-base"
QUESTION_MODEL = "facebook/dpr-question_encoder-single-nq-base"


@dataclass(frozen=True)
class Passage:
    title: str
    text: str


class DPRRetriever:
    @torch.inference_mode()
    def __init__(self, passages: list[Passage], device: torch.device):
        if not passages:
            raise ValueError("The passage corpus is empty.")
        self.passages = tuple(passages)
        self.device = device

        tokenizer = DPRContextEncoderTokenizerFast.from_pretrained(CONTEXT_MODEL)
        encoder = DPRContextEncoder.from_pretrained(CONTEXT_MODEL)
        encoder.to(device).eval().requires_grad_(False)
        inputs = tokenizer(
            [passage.title for passage in passages],
            [passage.text for passage in passages],
            padding=True, truncation=True, max_length=256, return_tensors="pt",
        ).to(device)
        self.passage_vectors = encoder(**inputs).pooler_output  # [N, 768]
        del encoder

        self.tokenizer = DPRQuestionEncoderTokenizerFast.from_pretrained(QUESTION_MODEL)
        self.encoder = DPRQuestionEncoder.from_pretrained(QUESTION_MODEL)
        self.encoder.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def retrieve(self, question: str, k: int) -> tuple[list[Passage], torch.Tensor]:
        if not 1 <= k <= len(self.passages):
            raise ValueError(f"k must be between 1 and {len(self.passages)}.")
        inputs = self.tokenizer(
            question, truncation=True, max_length=64, return_tensors="pt",
        ).to(self.device)
        query = self.encoder(**inputs).pooler_output[0]  # [768]
        scores, indices = (self.passage_vectors @ query).topk(k)
        return [self.passages[index] for index in indices.tolist()], scores