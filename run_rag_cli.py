"""Run the frozen RAG-Sequence demo on a JSON corpus."""

import argparse
import json
from pathlib import Path

import torch

from src.rag.generation import BartGenerator
from src.rag.retrieval import DPRRetriever, Passage
from src.rag.sequence import answer_question


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--corpus", type=Path, default=Path("example/passages.json"))
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    try:
        rows = json.loads(args.corpus.read_text(encoding="utf-8"))
        passages = [Passage(**row) for row in rows]
    except (OSError, ValueError, TypeError) as error:
        parser.error(f"could not load {args.corpus}: {error}")
    if not args.question.strip():
        parser.error("question must contain text")
    if not 1 <= args.top_k <= len(passages):
        parser.error(f"--top-k must be between 1 and {len(passages)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    retriever = DPRRetriever(passages, device)
    generator = BartGenerator(device)
    result = answer_question(args.question, retriever, generator, args.top_k)
    print(json.dumps({"device": str(device), **result}, indent=2))


if __name__ == "__main__":
    main()