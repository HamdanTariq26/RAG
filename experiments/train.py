"""Fit RAG-Sequence with deterministic sample order and atomic restart points."""

import argparse
import json
import os
import random

import torch
from torch.utils.data import DataLoader

from .data import ROOT, Questions, load_data
from src.rag.generation import BartGenerator
from src.rag.training import rag_sequence_loss
from src.rag.natural_questions import write_json


def atomic_save(path, payload):
    tmp = path.with_suffix(".partial")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("nq", "squad"))
    parser.add_argument("--interrupt-after", type=int)
    args = parser.parse_args()
    directory = ROOT / args.dataset / "fit"
    directory.mkdir(parents=True, exist_ok=True)
    tune = json.loads((ROOT / "benchmark.json").read_text())
    accumulation = tune["accumulation"]
    rows, retriever = load_data(args.dataset, torch.device("cuda"))
    train = list(rows["train"])
    random.Random(42).shuffle(train)
    validation, train = train[:16], train[16:]
    schedule = []
    for epoch in range(2):
        order = list(train)
        random.Random(42 + epoch).shuffle(order)
        schedule.extend(order)
    torch.manual_seed(42)
    generator = BartGenerator(torch.device("cuda"))
    bart = generator.model.requires_grad_(True).train()
    query = retriever.question_encoder.encoder.requires_grad_(True).train()
    optimizer = torch.optim.AdamW(
        [
            {"params": bart.parameters(), "lr": tune["lr"]},
            {"params": query.parameters(), "lr": tune["lr"] / 3},
        ],
        fused=True,
    )
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    config = dict(
        dataset=args.dataset,
        seed=42,
        epochs=2,
        top_k=5,
        accumulation=accumulation,
        precision=str(dtype),
        lr=tune["lr"],
        train_ids=[r["id"] for r in train],
        validation_ids=[r["id"] for r in validation],
        generator_revision=bart.config._commit_hash,
    )
    prior = directory / "resume.pt"
    start = 0
    history = []
    if prior.exists():
        state = torch.load(prior, map_location="cpu", weights_only=True)
        if config != state["config"]:
            raise ValueError("Resume configuration mismatch")
        bart.load_state_dict(state["bart"])
        query.load_state_dict(state["query"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        start, history = state["offset"], state["history"]
        del state
        print(f"Restored optimizer, models and RNG at example {start}", flush=True)
    write_json(directory / "config.json", config)

    def compute(row):
        with torch.autocast("cuda", dtype=dtype):
            return rag_sequence_loss(
                row["question"], row["answers"][0], retriever, generator, 5
            )

    loader = DataLoader(
        Questions(schedule[start:]),
        batch_size=None,
        num_workers=tune["workers"],
        generator=torch.Generator().manual_seed(42),
    )
    group_loss = 0.0
    for offset, row in enumerate(loader, start + 1):
        group_start = ((offset - 1) // accumulation) * accumulation
        count = min(accumulation, len(schedule) - group_start)
        loss = compute(row)
        group_loss += loss.detach().item() / count
        scaler.scale(loss / count).backward()
        if offset != group_start + count:
            continue
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            list(bart.parameters()) + list(query.parameters()),
            1.0,
            error_if_nonfinite=True,
        )
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        history.append(dict(offset=offset, training_nll=group_loss))
        group_loss = 0.0
        if (
            offset % (accumulation * 32) == 0
            or offset == len(schedule)
            or offset == args.interrupt_after
        ):
            bart.eval()
            query.eval()
            with torch.no_grad():
                history[-1]["validation_nll"] = sum(
                    compute(r).item() for r in validation
                ) / len(validation)
            bart.train()
            query.train()
            atomic_save(
                prior,
                dict(
                    config=config,
                    offset=offset,
                    history=history,
                    bart=bart.state_dict(),
                    query=query.state_dict(),
                    optimizer=optimizer.state_dict(),
                    scaler=scaler.state_dict(),
                    rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),
                ),
            )
            write_json(directory / "curve.json", history)
            if offset == args.interrupt_after:
                print(
                    f"Controlled interruption after atomic checkpoint at {offset}",
                    flush=True,
                )
                return
    atomic_save(
        directory / "weights.pt",
        dict(bart=bart.state_dict(), query=query.state_dict(), config=config),
    )


if __name__ == "__main__":
    main()
