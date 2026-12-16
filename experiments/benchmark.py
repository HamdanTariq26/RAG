"""Measure loader overhead, materialized index reuse and small RAG optimizer runs."""

import time
import torch
from torch.utils.data import DataLoader
from .data import ROOT, Questions, load_data
from src.rag.generation import BartGenerator
from src.rag.training import rag_sequence_loss
from src.rag.natural_questions import write_json


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    t = time.perf_counter()
    rows, r = load_data("nq", device)
    index_load = time.perf_counter() - t
    ds = Questions(rows["train"])
    workers = {}
    for w in (0, 2):
        t = time.perf_counter()
        for row in DataLoader(ds, batch_size=None, num_workers=w):
            pass
        workers[w] = time.perf_counter() - t
    timings = []
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    initial = {
        k: v.detach().cpu().clone()
        for k, v in r.question_encoder.encoder.state_dict().items()
    }
    for lr, acc in ((1e-5, 1), (3e-5, 1), (1e-5, 4), (3e-5, 4)):
        torch.manual_seed(42)
        g = BartGenerator(device)
        b = g.model.requires_grad_(True).train()
        q = r.question_encoder.encoder.requires_grad_(True).train()
        q.load_state_dict(initial)
        opt = torch.optim.AdamW(
            [
                {"params": b.parameters(), "lr": lr},
                {"params": q.parameters(), "lr": lr / 3},
            ],
            fused=True,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        for i, row in enumerate(ds.rows[:8], 1):
            with torch.autocast("cuda", dtype=dtype):
                loss = rag_sequence_loss(row["question"], row["answers"][0], r, g, 5)
            scaler.scale(loss / acc).backward()
            if i % acc == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    list(b.parameters()) + list(q.parameters()),
                    1.0,
                    error_if_nonfinite=True,
                )
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - t
        b.eval()
        q.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
            val = (
                sum(
                    rag_sequence_loss(
                        row["question"], row["answers"][0], r, g, 5
                    ).item()
                    for row in ds.rows[8:16]
                )
                / 8
            )
        timings.append(
            dict(
                lr=lr,
                accumulation=acc,
                seconds_for_8=seconds,
                validation_nll=val,
                peak_bytes=torch.cuda.max_memory_allocated(),
            )
        )
        del opt, b, g, loss
    best = min(timings, key=lambda x: x["validation_nll"])
    write_json(
        ROOT / "benchmark.json",
        dict(
            trials=timings,
            workers=min(workers, key=workers.get),
            loader_seconds=workers,
            lr=best["lr"],
            accumulation=best["accumulation"],
            index_load_seconds=index_load,
            device=torch.cuda.get_device_name(),
        ),
    )


if __name__ == "__main__":
    main()
