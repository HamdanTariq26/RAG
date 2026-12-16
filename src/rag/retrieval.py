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
CONTEXT_REVISION = "bb21a3c2b1656d60c6a8e920283bc40dabddadb8"
QUESTION_REVISION = "d04a52f6d2f96c60117a925e8c24c4043a75f265"
PASSAGE_BATCH_SIZE = 32


@dataclass(frozen=True)
class Passage:
    title: str
    text: str
    id: str | None = None


class DPRQuestionEmbedder:
    def __init__(self, model_id: str, device: torch.device, *, revision: str | None = None):
        self.device = device
        if revision is None and model_id == QUESTION_MODEL:
            revision = QUESTION_REVISION
        self.tokenizer = DPRQuestionEncoderTokenizerFast.from_pretrained(model_id, revision=revision)
        self.encoder = DPRQuestionEncoder.from_pretrained(model_id, revision=revision)
        self.encoder.to(device).eval().requires_grad_(False)

    def tokenize(self, question: str):
        return self.tokenizer(
            question, truncation=True, max_length=128, return_tensors="pt",
        ).to(self.device)

    @torch.inference_mode()
    def encode(self, question: str) -> torch.Tensor:
        return self.encoder(**self.tokenize(question)).pooler_output  # [1, 768]


class DPRRetriever:
    @torch.inference_mode()
    def __init__(self, passages: list[Passage], device: torch.device):
        if not passages:
            raise ValueError("The passage corpus is empty.")
        self.passages = tuple(passages)
        self.device = device

        tokenizer = DPRContextEncoderTokenizerFast.from_pretrained(CONTEXT_MODEL, revision=CONTEXT_REVISION)
        encoder = DPRContextEncoder.from_pretrained(CONTEXT_MODEL, revision=CONTEXT_REVISION)
        encoder.to(device).eval().requires_grad_(False)
        embeddings = []
        for start in range(0, len(passages), PASSAGE_BATCH_SIZE):
            batch = passages[start:start + PASSAGE_BATCH_SIZE]
            inputs = tokenizer(
                [passage.title for passage in batch],
                [passage.text for passage in batch],
                padding=True, truncation=True, max_length=256, return_tensors="pt",
            ).to(device)
            embeddings.append(encoder(**inputs).pooler_output)
        self.passage_vectors = torch.cat(embeddings, dim=0)  # [N, 768]
        del encoder

        self.question_encoder = DPRQuestionEmbedder(QUESTION_MODEL, device)

    @torch.inference_mode()
    def retrieve(self, question: str, k: int) -> tuple[list[Passage], torch.Tensor]:
        if not 1 <= k <= len(self.passages):
            raise ValueError(f"k must be between 1 and {len(self.passages)}.")
        query = self.question_encoder.encode(question)[0]
        scores, indices = (self.passage_vectors @ query).topk(k)
        return [self.passages[index] for index in indices.tolist()], scores
