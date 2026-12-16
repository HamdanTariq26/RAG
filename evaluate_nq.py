"""Evaluate RAG-Sequence on the saved Natural Questions dev pilot."""

import argparse
import json
from pathlib import Path

import torch
import transformers

from src.rag.evaluation import exact_match, index_answer_matches, summarize_predictions
from src.rag.generation import CONTEXT_FORMATS, GENERATOR_MODEL, BartGenerator
from src.rag.natural_questions import write_json
from src.rag.sequence import answer_question
from src.rag.wiki_index import MANIFEST_FILE, WikiFaissRetriever, file_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("data/nq/pilot.json"))
    parser.add_argument("--index-dir", type=Path, default=Path("data/wiki/nq-100k"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--generator-model", default=GENERATOR_MODEL)
    parser.add_argument("--context-format", choices=CONTEXT_FORMATS)
    parser.add_argument("--checkpoint", type=Path, help="Evaluate locally trained BART and DPR weights")
    args = parser.parse_args()

    dev = json.loads(args.pilot.read_text(encoding="utf-8"))["dev"]
    if not dev or len({row["id"] for row in dev}) != len(dev):
        parser.error("the dev split must contain unique question IDs")
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True) if args.checkpoint else None
    metadata = weights["metadata"] if weights is not None else {}
    expected_format = metadata.get("context_format", "pilot") if weights is not None else "reference"
    context_format = args.context_format or expected_format
    if weights is not None and context_format != expected_format:
        parser.error("the context format must match the checkpoint's training format")
    if args.output is None:
        if args.checkpoint is not None:
            args.output = args.checkpoint.parent / "dev.json"
        else:
            name = "frozen-baseline.json" if context_format == "pilot" else "frozen-reference.json"
            args.output = args.pilot.parent / name
    args.output.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    retriever = WikiFaissRetriever(args.index_dir, device)
    if args.top_k > len(retriever.passages):
        parser.error("--top-k exceeds the number of indexed passages")
    generator = BartGenerator(device, model_id=args.generator_model, context_format=context_format)
    config = {
        "split": "dev",
        "pilot_sha256": file_sha256(args.pilot),
        "index_manifest_sha256": file_sha256(args.index_dir / MANIFEST_FILE),
        "generator": args.generator_model,
        "generator_revision": getattr(generator.model.config, "_commit_hash", None),
        "top_k": args.top_k,
        "decoding": "greedy thorough",
        "dtype": str(next(generator.model.parameters()).dtype),
        "device": str(device),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
    }
    if context_format != "pilot":
        config["context_format"] = context_format
    if weights is not None:
        for field in ("generator", "generator_revision", "index_manifest_sha256"):
            if metadata[field] != config[field]:
                parser.error(f"checkpoint {field} does not match this evaluation")
        if set(metadata["train_ids"]) & {row["id"] for row in dev}:
            parser.error("the checkpoint was trained on questions in this dev split")
        generator.model.load_state_dict(weights["bart"])
        retriever.question_encoder.encoder.load_state_dict(weights["question_encoder"])
        del weights
        config["checkpoint_sha256"] = file_sha256(args.checkpoint)
    if args.output.exists():
        checkpoint = json.loads(args.output.read_text(encoding="utf-8"))
        if checkpoint["configuration"] != config:
            parser.error("the output belongs to a different evaluation, so choose another --output")
        predictions = checkpoint["predictions"]
        if [row["id"] for row in predictions] != [row["id"] for row in dev[:len(predictions)]]:
            parser.error("the saved predictions do not match the dev question order")
    else:
        predictions = []

    if len(predictions) < len(dev):
        print(f"Checking answer coverage in {len(retriever.passages):,} passages.", flush=True)
        matches = index_answer_matches(dev, retriever.passages)
        covered = set().union(*matches.values()) if matches else set()
        print(f"Answer-containing corpus coverage: {len(covered)}/{len(dev)}.", flush=True)
        print(f"Starting dev evaluation at {len(predictions)}/{len(dev)}.", flush=True)

        for example in dev[len(predictions):]:
            question_id = example["id"]
            result = answer_question(example["question"], retriever, generator, args.top_k)
            passage_ids = [passage["id"] for passage in result["passages"]]
            hit_rank = next(
                (rank for rank, passage_id in enumerate(passage_ids, 1)
                 if question_id in matches.get(passage_id, ())),
                None,
            )
            predictions.append({
                "id": question_id,
                "question": example["question"],
                "accepted_answers": example["answers"],
                "prediction": result["answer"],
                "retrieved_passage_ids": passage_ids,
                "first_hit_rank": hit_rank,
                "corpus_coverage": question_id in covered,
                "retrieval_hit": hit_rank is not None,
                "exact_match": exact_match(result["answer"], example["answers"]),
            })
            write_json(args.output, {
                "configuration": config, "total_questions": len(dev), "predictions": predictions,
            })
            count = len(predictions)
            if count == 1 or count % 10 == 0 or count == len(dev):
                print(f"Evaluated {count}/{len(dev)} questions.", flush=True)

    metrics = summarize_predictions(predictions)
    write_json(args.output, {
        "configuration": config, "total_questions": len(dev),
        "metrics": metrics, "predictions": predictions,
    })
    print(f"Corpus coverage: {metrics['corpus_coverage']['percent']:.1f}%")
    print(f"Hit@{args.top_k}: {metrics['retrieval_hit']['percent']:.1f}%")
    print(f"Exact Match: {metrics['exact_match']['percent']:.1f}%")
    print(f"Saved predictions and metrics to {args.output}", flush=True)


if __name__ == "__main__":
    main()
