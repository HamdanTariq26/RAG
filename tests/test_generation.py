from types import SimpleNamespace

import torch

from src.rag.generation import BartGenerator
from src.rag.retrieval import Passage


class RecordingTokenizer:
    def __call__(self, texts, **options):
        self.texts = texts
        self.options = options
        return SimpleNamespace(to=lambda _device: None)


def test_reference_context_prepends_passage_and_uses_released_budget():
    generator = object.__new__(BartGenerator)
    generator.context_format = "reference"
    generator.device = torch.device("cpu")
    generator.tokenizer = RecordingTokenizer()
    generator.context_inputs("Who is it?", [Passage('"Title"', "Some  evidence.")])

    assert generator.tokenizer.texts == [" Title / Some evidence. // Who is it?"]
    assert generator.tokenizer.options == {
        "padding": "max_length", "truncation": True, "max_length": 300, "return_tensors": "pt",
    }
