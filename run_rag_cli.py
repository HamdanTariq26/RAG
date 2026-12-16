"""Run frozen RAG-Sequence on a JSON corpus or saved Wikipedia index."""

import argparse
import json
from pathlib import Path

import torch

from src.rag.generation import CONTEXT_FORMATS, GENERATOR_MODEL, BartGenerator
from src.rag.retrieval import DPRRetriever, Passage
from src.rag.sequence import answer_question


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    corpus_options = parser.add_mutually_exclusive_group()
    corpus_options.add_argument("--corpus", type=Path)
    corpus_options.add_argument("--index-dir", type=Path, help="Use a saved Wiki-DPR FAISS index")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--generator-model", default=GENERATOR_MODEL)
    parser.add_argument("--context-format", choices=CONTEXT_FORMATS, default="reference")
    args = parser.parse_args()

    if args.index_dir is None and args.corpus is None:
        args.index_dir = Path("data/wiki/nq-100k")

    if not args.question.strip():
        parser.error("question must contain text")
    if args.top_k < 1:
        parser.error("--top-k must be positive")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        if args.index_dir is not None:
            from src.rag.wiki_index import WikiFaissRetriever

            retriever = WikiFaissRetriever(args.index_dir, device)
        else:
            rows = json.loads(args.corpus.read_text(encoding="utf-8"))
            passages = [Passage(**row) for row in rows]
            if args.top_k > len(passages):
                parser.error(f"--top-k cannot exceed the {len(passages)} available passages")
            retriever = DPRRetriever(passages, device)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(f"could not load passages: {error}")
    if args.top_k > len(retriever.passages):
        parser.error(f"--top-k cannot exceed the {len(retriever.passages)} available passages")
    generator = BartGenerator(device, model_id=args.generator_model, context_format=args.context_format)
    result = answer_question(args.question, retriever, generator, args.top_k)
    print(json.dumps({"device": str(device), **result}, indent=2))


if __name__ == "__main__":
    main()
