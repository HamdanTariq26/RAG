"""Prepare the shared search corpus for the Natural Questions pilot."""

import argparse
import hashlib
import json
from pathlib import Path

from src.rag.natural_questions import download_if_missing, write_json
from src.rag.nq_corpus import DPR_TRAIN_CONTEXTS_URL, PASSAGE_WORDS, build_corpus


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/nq"))
    parser.add_argument("--limit", type=int, default=10_000)
    args = parser.parse_args()

    try:
        pilot = json.loads((args.data_dir / "pilot.json").read_text(encoding="utf-8"))
        train_questions = [row["question"] for row in pilot["train"]]
        raw_dir = args.data_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        source = raw_dir / DPR_TRAIN_CONTEXTS_URL.rsplit("/", 1)[-1]
        download_if_missing(DPR_TRAIN_CONTEXTS_URL, source)

        passages, stats = build_corpus(
            source, train_questions, limit=args.limit, seed=pilot["seed"],
        )
        output = args.data_dir / "passages.json"
        write_json(output, passages)
        with source.open("rb") as stream:
            source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        with output.open("rb") as stream:
            corpus_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        write_json(args.data_dir / "corpus_manifest.json", {
            "source": DPR_TRAIN_CONTEXTS_URL,
            "source_sha256": source_hash,
            "corpus_sha256": corpus_hash,
            "seed": pilot["seed"],
            "limit": args.limit,
            "words_per_passage": PASSAGE_WORDS,
            "passage_count": len(passages),
            "pilot_train_count": len(train_questions),
            **stats,
        })
    except (OSError, EOFError, KeyError, ValueError) as error:
        parser.exit(1, f"Could not prepare the NQ corpus: {error}\n")

    print(f"Saved {len(passages):,} passages to {output}")
    print(f"Matched {stats['training_questions_matched']}/{len(train_questions)} pilot training questions.")


if __name__ == "__main__":
    main()
