"""Full DPR Open-NQ training. Each source row and each annotation is retained."""

import ast
import csv
import json
import math
import random
import shutil
from pathlib import Path

import faiss
import torch
from transformers import get_linear_schedule_with_warmup

from experiments.train import atomic_save
from src.rag.evaluation import exact_match
from src.rag.natural_questions import DPR_QA_ROOT, download_if_missing, write_json
from src.rag.nq_reference import (
    TARGET_LENGTH,
    NQGenerator,
    next_token_scores,
    question_text,
    target_ids,
)
from src.rag.sequence import marginal_log_probs
from src.rag.wiki_index import WikiFaissRetriever, file_sha256

ROOT = Path("data/p13/nq-reference")
INDEX = Path("data/wiki/nq-100k")
BATCH = 32
EPOCHS = 3
K = 5
SOURCE_HASHES = {
    "train": "e542ca0876138cdba632967cd8dede0bb719438b5b8b7a2c71d7eee069663190",
    "dev": "95ab55300a28f079302502da5fe48b0e4ced4b25e111fa03d08cb1ba361834c1",
    "test": "480cfe1d5b81bedd879ffe7c6a9ec294d317811e71c44daabfe242ca9d719d46",
}


def splits():
    rows = {}
    hashes = {}
    for split in ("train", "dev", "test"):
        path = Path(f"data/nq/raw/nq-{split}.qa.csv")
        path.parent.mkdir(exist_ok=True, parents=True)
        download_if_missing(f"{DPR_QA_ROOT}/{path.name}", path)
        hashes[split] = file_sha256(path)
        if hashes[split] != SOURCE_HASHES[split]:
            raise ValueError(f"Unexpected Open-NQ source hash for {path}")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows[split] = [
                {"id": f"{split}-{i}", "question": q, "answers": ast.literal_eval(a)}
                for i, (q, a) in enumerate(csv.reader(stream, delimiter="\t"))
            ]
        if any(not r["answers"] or not r["question"].strip() for r in rows[split]):
            raise ValueError(f"Invalid row in {path}")
    return rows, hashes


def loss_batch(batch, r, g):
    questions, answers = zip(*batch)
    enc = r.question_encoder
    tokens, decoded = question_text(enc, questions)
    query = enc.encoder(**tokens).pooler_output
    _, ids = r.index.search(query.detach().float().cpu().numpy(), K)
    if (ids < 0).any():
        raise ValueError("Incomplete top-k retrieval")
    docs = (
        torch.from_numpy(r.index.reconstruct_batch(ids.flatten()))
        .to(r.device)
        .view(len(batch), K, -1)
    )
    with torch.autocast("cuda", enabled=False):
        scores = (docs.float() * query[:, None, :].float()).sum(-1)
    contexts = [
        g.context_inputs(q, [r.passages[j] for j in indices])
        for q, indices in zip(decoded, ids)
    ]
    inputs = {name: torch.cat([x[name] for x in contexts]) for name in contexts[0]}
    width = int(inputs["attention_mask"].sum(-1).max())
    inputs = {k: v[:, :width] for k, v in inputs.items()}
    decoder = target_ids(g.tokenizer, answers, r.device).repeat_interleave(K, 0)
    logits = g.model(**inputs, decoder_input_ids=decoder, use_cache=False).logits
    ll = next_token_scores(logits, decoder, g.tokenizer.pad_token_id).view(
        len(batch), K
    )
    return -marginal_log_probs(scores, ll).sum()


@torch.inference_mode()
def validate(rows, retriever, generator, epoch, config):
    path = ROOT / "fit" / f"dev-{epoch}.json"
    predictions = []
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf8"))
        predictions = saved["predictions"]
        if saved["config"] != config or [x["id"] for x in predictions] != [
            q["id"] for q in rows[: len(predictions)]
        ]:
            raise ValueError("Incompatible dev predictions")
    for row in rows[len(predictions) :]:
        passages, scores = retriever.retrieve(row["question"], K)
        _, decoded = question_text(retriever.question_encoder, [row["question"]])
        candidates, ll = generator.score_candidates(
            decoded[0], passages, max_length=TARGET_LENGTH
        )
        score = marginal_log_probs(scores, ll)
        if not torch.isfinite(score).all():
            raise ValueError("Invalid dev score")
        prediction = candidates[score.argmax().item()]
        dev_nll = loss_batch(
            [(row["question"], row["answers"][0])], retriever, generator
        ).item()
        if not math.isfinite(dev_nll):
            raise ValueError("Non-finite dev loss")
        predictions.append(
            {
                "id": row["id"],
                "prediction": prediction,
                "nll": dev_nll,
                "answers": row["answers"],
                "em": exact_match(prediction, row["answers"]),
                "passage_ids": [p.id for p in passages],
            }
        )
        if len(predictions) % 100 == 0 or len(predictions) == len(rows):
            write_json(
                path, {"config": config, "epoch": epoch, "predictions": predictions}
            )
    return (
        sum(x["em"] for x in predictions) / len(rows),
        sum(x["nll"] for x in predictions) / len(rows),
    )


def train(interrupt=False):
    ROOT.mkdir(parents=True, exist_ok=True)
    fit = ROOT / "fit"
    fit.mkdir(exist_ok=True)
    rows, hashes = splits()
    pairs = [(row["question"], a) for row in rows["train"] for a in row["answers"]]
    if len(pairs) != 96676 or [len(rows[s]) for s in ("train", "dev", "test")] != [
        79168,
        8757,
        3610,
    ]:
        raise ValueError("Check DPR release before training")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This run requires Falcon BF16")
    torch.manual_seed(42)
    faiss.omp_set_num_threads(4)
    r = WikiFaissRetriever(INDEX, torch.device("cuda"))
    if r.index.ntotal != 100000:
        raise ValueError("Expected the 100k index")
    g = NQGenerator(r.device)
    bart = g.model.requires_grad_(True).train()
    query = r.question_encoder.encoder.requires_grad_(True).train()
    opt = torch.optim.AdamW(
        list(bart.parameters()) + list(query.parameters()),
        lr=5e-5,
        eps=1e-8,
        weight_decay=0.0,
        fused=True,
    )
    updates = math.ceil(len(pairs) / BATCH) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(opt, 0, updates)
    cfg = {
        "sources": hashes,
        "index": file_sha256(INDEX / "manifest.json"),
        "questions": {s: len(v) for s, v in rows.items()},
        "pairs_per_epoch": len(pairs),
        "epochs": EPOCHS,
        "seed": 42,
        "top_k": K,
        "effective_batch": BATCH,
        "optimizer": "AdamW",
        "weight_decay": 0.0,
        "lr": 5e-5,
        "schedule": "linear",
        "warmup": 0,
        "updates": updates,
        "microbatch": 2,
        "clip": 1.0,
        "source_length": 128,
        "target_length": 25,
        "label_smoothing": 0.0,
        "protocol": "nq-reference-v1",
        "precision": "bf16",
        "generator": g.model.config._commit_hash,
    }
    prior = fit / "resume.pt"
    offset = 0
    history = []
    if prior.exists():
        state = torch.load(prior, map_location="cpu", weights_only=True)
        if state["config"] != cfg:
            raise ValueError("Checkpoint and input configuration differ")
        bart.load_state_dict(state["bart"])
        query.load_state_dict(state["query"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["cuda"])
        offset, history = state["offset"], state["history"]
        del state
        if (
            scheduler.last_epoch != len(history)
            or not history
            or history[-1]["offset"] != offset
        ):
            raise ValueError("Resume offset, history and scheduler disagree")
        print("Restored", offset, flush=True)
    write_json(fit / "config.json", cfg)
    metrics = []
    for epoch in range(EPOCHS):
        if offset > (epoch + 1) * len(pairs):
            metrics.append(json.loads((fit / f"epoch-{epoch + 1}.json").read_text()))
            continue
        order = pairs.copy()
        random.Random(42 + epoch).shuffle(order)
        start = max(0, offset - epoch * len(order))
        for i in range(start, len(order), BATCH):
            batch = order[i : i + BATCH]
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for j in range(0, len(batch), 2):
                chunk = batch[j : j + 2]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = loss_batch(chunk, r, g) / len(batch)
                loss.backward()
                total += loss.detach().item()
            torch.nn.utils.clip_grad_norm_(
                list(bart.parameters()) + list(query.parameters()),
                1.0,
                error_if_nonfinite=True,
            )
            lr = scheduler.get_last_lr()[0]
            opt.step()
            scheduler.step()
            offset = epoch * len(order) + i + len(batch)
            history.append({"offset": offset, "nll": total, "lr": lr})
            if interrupt or len(history) % 128 == 0 or i + len(batch) == len(order):
                atomic_save(
                    prior,
                    {
                        "config": cfg,
                        "bart": bart.state_dict(),
                        "query": query.state_dict(),
                        "optimizer": opt.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "cpu": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state(),
                        "offset": offset,
                        "history": history,
                    },
                )
                write_json(fit / "curve.json", history)
                print(
                    "Saved",
                    offset,
                    total,
                    torch.cuda.max_memory_allocated(),
                    flush=True,
                )
                if interrupt:
                    return
        bart.eval()
        query.eval()
        em, dev_nll = validate(rows["dev"], r, g, epoch + 1, cfg)
        metric = {
            "epoch": epoch + 1,
            "dev_em": em,
            "dev_nll": dev_nll,
            "offset": offset,
        }
        atomic_save(
            fit / f"epoch-{epoch + 1}.pt",
            {
                "config": cfg,
                "bart": bart.state_dict(),
                "query": query.state_dict(),
                "selection": metric,
            },
        )
        write_json(fit / f"epoch-{epoch + 1}.json", metric)
        metrics.append(metric)
        print("Dev metrics", metric, flush=True)
        bart.train()
        query.train()
    best = max(metrics, key=lambda item: item["dev_em"])
    source = fit / f"epoch-{best['epoch']}.pt"
    write_json(
        fit / "selection.json",
        {"best": best, "epochs": metrics, "sha256": file_sha256(source)},
    )

    shutil.copyfile(source, fit / "weights.partial")
    (fit / "weights.partial").replace(fit / "weights.pt")
