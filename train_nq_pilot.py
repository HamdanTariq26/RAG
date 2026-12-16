"""Jointly fine-tune BART and DPR on the Natural Questions pilot training split."""

import argparse
import json
import random
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from src.rag.generation import CONTEXT_FORMATS, GENERATOR_MODEL, BartGenerator
from src.rag.natural_questions import write_json
from src.rag.training import rag_sequence_loss
from src.rag.wiki_index import MANIFEST_FILE, WikiFaissRetriever, file_sha256

TOP_K = 5
GENERATOR_LR = 3e-5
QUESTION_LR = 1e-5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("data/nq/pilot.json"))
    parser.add_argument("--index-dir", type=Path, default=Path("data/wiki/nq-100k"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/nq/joint-pilot"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--context-format", choices=CONTEXT_FORMATS, default="reference")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if not torch.cuda.is_available():
        parser.error("this full-parameter run needs a CUDA GPU")
    if args.output_dir.exists():
        parser.error("choose an output directory that does not exist")

    pilot = json.loads(args.pilot.read_text(encoding="utf-8"))
    train = pilot["train"]
    train_ids = {row["id"] for row in train}
    dev_ids = {row["id"] for row in pilot["dev"]}
    pairs = [(row["question"], answer) for row in train for answer in row["answers"]]
    if not pairs or len(train_ids) != len(train) or train_ids & dev_ids:
        parser.error("the pilot must have unique, non-overlapping train and dev questions")

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda")
    bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=not bf16)

    retriever = WikiFaissRetriever(args.index_dir, device)
    generator = BartGenerator(device, context_format=args.context_format)
    question_encoder = retriever.question_encoder.encoder.requires_grad_(True).train()
    bart = generator.model.requires_grad_(True).train()
    bart.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    optimizer = torch.optim.Adam([
        {"params": bart.parameters(), "lr": GENERATOR_LR},
        {"params": question_encoder.parameters(), "lr": QUESTION_LR},
    ], fused=True)
    history = []
    print(f"Training on {len(train)} questions and {len(pairs)} question-answer pairs per epoch.", flush=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()

    for epoch in range(args.epochs):
        loss_sum = 0.0
        dpr_steps_with_gradient = 0
        for step, (question, answer) in enumerate(rng.sample(pairs, len(pairs)), 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dtype):
                loss = rag_sequence_loss(question, answer, retriever, generator, TOP_K)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite sequence loss at epoch {epoch + 1}, pair {step}.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(bart.parameters(), 1.0)
            dpr_norm = torch.nn.utils.clip_grad_norm_(question_encoder.parameters(), 1.0).item()
            dpr_steps_with_gradient += 0 < dpr_norm < float("inf")
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach().item()
            if step % 50 == 0:
                print(f"Epoch {epoch + 1}/{args.epochs}: {step}/{len(pairs)} pairs, mean NLL {loss_sum / step:.2f}", flush=True)
        history.append({
            "epoch": epoch + 1,
            "mean_training_nll": loss_sum / len(pairs),
            "dpr_steps_with_gradient": dpr_steps_with_gradient,
        })
        print(f"Epoch {epoch + 1} complete: mean training NLL {history[-1]['mean_training_nll']:.3f}", flush=True)

    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    duration = time.perf_counter() - started
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    metadata = {
        "generator": GENERATOR_MODEL,
        "context_format": args.context_format,
        "generator_revision": getattr(bart.config, "_commit_hash", None),
        "pilot_sha256": file_sha256(args.pilot),
        "index_manifest_sha256": file_sha256(args.index_dir / MANIFEST_FILE),
        "train_ids": sorted(train_ids),
        "train_questions": len(train),
        "pairs_per_epoch": len(pairs),
        "epochs": args.epochs,
        "seed": args.seed,
        "training_top_k": TOP_K,
        "precision": str(dtype),
        "optimizer": "Adam",
        "bart_lr": GENERATOR_LR,
        "dpr_question_lr": QUESTION_LR,
        "history": history,
        "training_seconds": duration,
        "peak_cuda_bytes_allocated": peak,
    }
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as temporary:
        bundle = Path(temporary) / "checkpoint"
        bundle.mkdir()
        torch.save({
            "metadata": metadata,
            "bart": bart.state_dict(),
            "question_encoder": question_encoder.state_dict(),
        }, bundle / "weights.pt")
        write_json(bundle / "training.json", metadata)
        bundle.rename(args.output_dir)
    print(f"Saved trained models to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
