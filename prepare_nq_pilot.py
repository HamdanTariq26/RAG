"""Prepare reproducible Natural Questions train/dev samples for the RAG pilot."""

import argparse
from pathlib import Path

from src.rag.natural_questions import DPR_QA_URLS, build_pilot, download_if_missing, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/nq"))
    parser.add_argument("--train-size", type=int, default=200)
    parser.add_argument("--dev-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_dir = args.data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    try:
        for split, url in DPR_QA_URLS.items():
            path = raw_dir / url.rsplit("/", 1)[-1]
            download_if_missing(url, path)
            paths[split] = path
        pilot = build_pilot(
            paths["train"], paths["dev"],
            train_size=args.train_size, dev_size=args.dev_size, seed=args.seed,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"Could not prepare the NQ pilot: {error}\n")

    output_path = args.data_dir / "pilot.json"
    write_json(output_path, pilot)

    print(f"Saved {len(pilot['train'])} train and {len(pilot['dev'])} dev questions to {output_path}")
    print(f"Removed {pilot['train_overlap_removed']} overlapping questions from train.")


if __name__ == "__main__":
    main()
