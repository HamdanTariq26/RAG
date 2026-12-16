"""Overfit a manually reviewed batch from the Natural Questions training split."""

import argparse
import json
import random
import time
from pathlib import Path

import torch

from src.rag.evaluation import exact_match
from src.rag.generation import CONTEXT_FORMATS, GENERATOR_MODEL, BartGenerator
from src.rag.natural_questions import read_questions, write_json
from src.rag.sequence import answer_question
from src.rag.training import rag_sequence_loss
from src.rag.wiki_index import MANIFEST_FILE, WikiFaissRetriever, file_sha256

TOP_K = 5
GENERATOR_LR = 3e-5
QUESTION_LR = 1e-5


def train_examples(train_path: Path, selection_path: Path) -> list[dict]:
    training = {row.id: row for row in read_questions(train_path).values()}
    selected = json.loads(selection_path.read_text(encoding="utf-8"))
    ids = [row["id"] for row in selected]
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= training.keys():
        raise ValueError("Selection must contain unique IDs from the official training split.")
    examples = []
    for row in selected:
        example = training[row["id"]]
        if row["target"] not in example.answers:
            raise ValueError(f"Target is not an accepted answer for {row['id']}.")
        examples.append({
            "id": example.id, "question": example.question, "answers": example.answers,
            "target": row["target"], "evidence_id": row["evidence_id"],
        })
    return examples


@torch.no_grad()
def inspect_predictions(examples, retriever, generator, dtype):
    retriever.question_encoder.encoder.eval()
    generator.model.eval()
    observations = []
    for example in examples:
        question = example["question"]
        with torch.autocast("cuda", dtype=dtype):
            loss = rag_sequence_loss(question, example["target"], retriever, generator, TOP_K)
            result = answer_question(question, retriever, generator, TOP_K)
        passage_ids = [passage["id"] for passage in result["passages"]]
        observations.append({
            "id": example["id"],
            "question": question,
            "target": example["target"],
            "answer": result["answer"],
            "exact_match": exact_match(result["answer"], example["answers"]),
            "nll": loss.item(),
            "passages": passage_ids,
            "reviewed_evidence_retrieved": example["evidence_id"] in passage_ids,
        })
    return observations


def metrics(observations):
    count = len(observations)
    return {
        "mean_nll": sum(row["nll"] for row in observations) / count,
        "exact_match_count": sum(row["exact_match"] for row in observations),
        "reviewed_evidence_count": sum(row["reviewed_evidence_retrieved"] for row in observations),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, default=Path("data/nq/raw/nq-train.qa.csv"))
    parser.add_argument("--selection", type=Path, default=Path("data/nq/overfit-examples.json"))
    parser.add_argument("--index-dir", type=Path, default=Path("data/wiki/nq-100k"))
    parser.add_argument("--output", type=Path, default=Path("data/nq/overfit-smoke.json"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--context-format", choices=CONTEXT_FORMATS, default="pilot")
    parser.add_argument("--fixed-batch", action="store_true", help="Disable dropout and accumulate one update over the reviewed batch.")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if not torch.cuda.is_available():
        parser.error("this full-parameter smoke test needs a CUDA GPU")

    examples = train_examples(args.train_file, args.selection)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda")
    bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=not bf16)

    retriever = WikiFaissRetriever(args.index_dir, device)
    generator = BartGenerator(device, context_format=args.context_format)
    question = retriever.question_encoder.encoder
    model = generator.model
    before = inspect_predictions(examples, retriever, generator, dtype)
    initial = metrics(before)
    if initial["reviewed_evidence_count"] != len(examples):
        # Retrieval rounding under mixed precision can move a near-tied passage.
        for example in examples:
            passages, _ = retriever.retrieve(example["question"], TOP_K)
            if example["evidence_id"] not in {passage.id for passage in passages}:
                raise ValueError(f"Reviewed passage was not retrieved for {example['id']}.")
    print(f"Before training: {initial}", flush=True)

    model.requires_grad_(True)
    question.requires_grad_(True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.Adam([
        {"params": model.parameters(), "lr": GENERATOR_LR},
        {"params": question.parameters(), "lr": QUESTION_LR},
    ], fused=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    first_gradients = {}
    history = []
    checkpoint = args.output.with_suffix(".resume.pt")
    first_epoch = 0
    if args.fixed_batch:
        optimizer.param_groups[0]["lr"] = 1e-4
        if checkpoint.exists():
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if state["selection"] != file_sha256(args.selection) or state["format"] != args.context_format:
                raise ValueError("Overfit checkpoint configuration mismatch")
            model.load_state_dict(state["model"])
            question.load_state_dict(state["query"])
            optimizer.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
            first_epoch, history, first_gradients = state["epoch"], state["history"], state["gradients"]
            rng.setstate(state["shuffle"])
            torch.cuda.set_rng_state(state["cuda_rng"])
            torch.set_rng_state(state["rng"])
            del state
    for epoch in range(first_epoch, args.epochs):
        polish = args.fixed_batch and epoch >= 512
        if polish:
            optimizer.param_groups[0]["lr"] = 1e-5
            optimizer.param_groups[1]["lr"] = 1e-6
        model.train(not args.fixed_batch)
        question.train(not args.fixed_batch)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        shuffled = rng.sample(examples, len(examples))
        for position, example in enumerate(shuffled, 1):
            if not args.fixed_batch:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dtype, enabled=not polish):
                loss = rag_sequence_loss(example["question"], example["target"], retriever, generator, TOP_K)
            if not torch.isfinite(loss):
                raise RuntimeError("Training produced a non-finite sequence loss.")
            losses.append(loss.detach().item())
            scaler.scale(loss / len(shuffled) if args.fixed_batch else loss).backward()
            if args.fixed_batch and position < len(shuffled):
                continue
            scaler.unscale_(optimizer)
            bart_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            dpr_norm = torch.nn.utils.clip_grad_norm_(question.parameters(), 1.0)
            if not first_gradients:
                first_gradients = {"bart_large": bart_norm.item(), "dpr_question": dpr_norm.item()}
                if not all(0 < norm < float("inf") for norm in first_gradients.values()):
                    raise RuntimeError("The first batch did not produce finite, nonzero gradients in both models.")
            scaler.step(optimizer)
            scaler.update()
        mean_loss = sum(losses) / len(losses)
        history.append({"epoch": epoch + 1, "mean_training_nll": mean_loss})
        print(f"Epoch {epoch + 1}/{args.epochs}: mean training NLL {mean_loss:.4f}", flush=True)

        if args.fixed_batch and (epoch + 1) % 64 == 0:
            temporary = checkpoint.with_suffix(".partial")
            torch.save(dict(model=model.state_dict(), query=question.state_dict(), optimizer=optimizer.state_dict(),
                            scaler=scaler.state_dict(), history=history, gradients=first_gradients, epoch=epoch + 1,
                            selection=file_sha256(args.selection), format=args.context_format, shuffle=rng.getstate(),
                            cuda_rng=torch.cuda.get_rng_state(), rng=torch.get_rng_state()), temporary)
            temporary.replace(checkpoint)
        if args.fixed_batch and mean_loss < 0.1:
            check = metrics(inspect_predictions(examples, retriever, generator, dtype))
            if check['exact_match_count'] == len(examples) and check['mean_nll'] < 0.1:
                break

    torch.cuda.synchronize()
    train_seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    after = inspect_predictions(examples, retriever, generator, dtype)
    final = metrics(after)
    report = {
        "configuration": {
            "generator": GENERATOR_MODEL,
            "context_format": args.context_format,
            "generator_revision": getattr(model.config, "_commit_hash", None),
            "train_source_sha256": file_sha256(args.train_file),
            "selection_sha256": file_sha256(args.selection),
            "index_manifest_sha256": file_sha256(args.index_dir / MANIFEST_FILE),
            "precision": str(dtype),
            "top_k": TOP_K,
            "seed": args.seed,
            "examples": len(examples),
            "epochs": len(history),
            "epoch_limit": args.epochs,
            "fixed_batch": args.fixed_batch,
            "optimizer": "Adam",
            "bart_lr": 1e-4 if args.fixed_batch else GENERATOR_LR,
            "dpr_question_lr": QUESTION_LR,
        },
        "first_step_gradient_norms": first_gradients,
        "training_seconds": train_seconds,
        "peak_cuda_bytes_allocated": peak,
        "before": {"metrics": initial, "predictions": before},
        "after": {"metrics": final, "predictions": after},
        "epochs": history,
    }
    write_json(args.output, report)
    print(f"After training: {final}", flush=True)
    print(f"First-step gradient norms: {first_gradients}", flush=True)
    print(f"Saved {args.output}", flush=True)
    if args.fixed_batch and (final["exact_match_count"] != len(examples) or final["mean_nll"] >= 0.1):
        raise RuntimeError("Fixed-batch convergence criterion was not met; see per-example NLL and predictions.")


if __name__ == "__main__":
    main()
