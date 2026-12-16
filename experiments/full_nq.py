"""Full DPR Open-NQ training. Each source row and each annotation is retained."""

import ast
import csv
import json
import random
from pathlib import Path

import faiss
import torch
from torch.nn import functional as F

from experiments.train import atomic_save
from src.rag.generation import BartGenerator
from src.rag.natural_questions import download_if_missing, DPR_QA_ROOT, write_json
from src.rag.sequence import marginal_log_probs
from src.rag.wiki_index import WikiFaissRetriever, file_sha256

ROOT = Path("data/p13/nq-full")
INDEX = Path("data/wiki/nq-100k")
BATCH = 32
EPOCHS = 2
K = 5


def splits():
    rows = {}
    hashes = {}
    for split in ("train", "dev", "test"):
        path = Path(f"data/nq/raw/nq-{split}.qa.csv")
        path.parent.mkdir(exist_ok=True, parents=True)
        download_if_missing(f"{DPR_QA_ROOT}/{path.name}", path)
        hashes[split] = file_sha256(path)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows[split] = [
                dict(id=f"{split}-{i}", question=q, answers=ast.literal_eval(a))
                for i, (q, a) in enumerate(csv.reader(stream, delimiter="\t"))
            ]
        if any(not r["answers"] or not r["question"].strip() for r in rows[split]):
            raise ValueError(f"Invalid row in {path}")
    return rows, hashes


def loss_batch(batch, r, g):
    questions, answers = zip(*batch)
    enc = r.question_encoder
    tokens = enc.tokenizer(
        list(questions),
        padding=True,
        truncation=True,
        max_length=64,
        return_tensors="pt",
    ).to(r.device)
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
        for q, indices in zip(questions, ids)
    ]
    inputs = {name: torch.cat([x[name] for x in contexts]) for name in contexts[0]}
    width = int(inputs["attention_mask"].sum(-1).max())
    inputs = {k: v[:, :width] for k, v in inputs.items()}
    labels = (
        g.tokenizer(text_target=list(answers), padding=True, return_tensors="pt")
        .input_ids.to(r.device)
        .repeat_interleave(K, 0)
    )
    decoder = g.model.prepare_decoder_input_ids_from_labels(labels=labels)
    logits = g.model(**inputs, decoder_input_ids=decoder, use_cache=False).logits
    nll = F.cross_entropy(
        logits.float().flatten(0, 1),
        labels.flatten(),
        ignore_index=g.tokenizer.pad_token_id,
        reduction="none",
    )
    ll = -nll.view(len(batch), K, -1).sum(-1)
    return -marginal_log_probs(scores, ll).sum()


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
    g = BartGenerator(r.device)
    bart = g.model.requires_grad_(True).train()
    query = r.question_encoder.encoder.requires_grad_(True).train()
    opt = torch.optim.Adam(
        [
            dict(params=bart.parameters(), lr=3e-5),
            dict(params=query.parameters(), lr=1e-5),
        ],
        fused=True,
    )
    cfg = dict(
        sources=hashes,
        index=file_sha256(INDEX / "manifest.json"),
        questions={s: len(v) for s, v in rows.items()},
        pairs_per_epoch=len(pairs),
        epochs=EPOCHS,
        seed=42,
        top_k=K,
        effective_batch=BATCH,
        optimizer="Adam",
        bart_lr=3e-5,
        query_lr=1e-5,
        precision="bf16",
        generator=g.model.config._commit_hash,
    )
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
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["cuda"])
        offset, history = state["offset"], state["history"]
        del state
        print("Restored", offset, flush=True)
    write_json(fit / "config.json", cfg)
    for epoch in range(EPOCHS):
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
            opt.step()
            offset = epoch * len(order) + i + len(batch)
            history.append(dict(offset=offset, nll=total))
            if interrupt or len(history) % 128 == 0 or i + len(batch) == len(order):
                atomic_save(
                    prior,
                    dict(
                        config=cfg,
                        bart=bart.state_dict(),
                        query=query.state_dict(),
                        optimizer=opt.state_dict(),
                        cpu=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state(),
                        offset=offset,
                        history=history,
                    ),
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
    atomic_save(
        fit / "weights.pt",
        dict(config=cfg, bart=bart.state_dict(), query=query.state_dict()),
    )
