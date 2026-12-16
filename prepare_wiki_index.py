"""Save a smaller December 2018 Wiki-DPR index for the NQ reproduction."""

import argparse
from pathlib import Path

import faiss
from huggingface_hub import hf_hub_download

from src.rag.wiki_index import DATASET, DATASET_REVISION, build_wiki_index

DEFAULT_SHARDS = (23, 76, 129)
SHARD_COUNT = 157


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/wiki/nq-100k"))
    parser.add_argument("--count", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shards", type=int, nargs="+", default=DEFAULT_SHARDS)
    args = parser.parse_args()

    numbers = sorted(set(args.shards))
    if len(numbers) != len(args.shards) or any(not 0 <= number < SHARD_COUNT for number in numbers):
        parser.error("provide unique shard numbers between 0 and 156")
    if args.count < len(numbers) or args.seed < 0:
        parser.error("choose at least one passage per shard and a nonnegative seed")
    if args.output_dir.exists():
        parser.error(f"{args.output_dir} already exists. Choose a new output directory.")

    shards = {}
    for number in numbers:
        name = f"data/psgs_w100/multiset/train-{number:05d}-of-{SHARD_COUNT:05d}.parquet"
        print(f"Opening Wiki-DPR shard {number}", flush=True)
        shards[name] = Path(hf_hub_download(DATASET, name, repo_type="dataset", revision=DATASET_REVISION))

    faiss.omp_set_num_threads(8)
    build_wiki_index(shards, args.output_dir, args.count, args.seed)
    print(f"Saved the index and metadata for {args.count:,} passages to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
