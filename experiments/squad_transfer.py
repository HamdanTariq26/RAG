"""Run from repository root: python -B -u -m experiments.squad_transfer"""

import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

import faiss
import torch
from transformers import (
    DPRContextEncoder,
    DPRContextEncoderTokenizerFast,
    get_linear_schedule_with_warmup,
)

from experiments.full_nq import ROOT as NQ_ROOT
from experiments.full_nq import K, loss_batch
from experiments.pretrained_ablations import MODES, evaluate_modes, metrics, save
from experiments.train import atomic_save
from src.rag.evaluation import exact_match
from src.rag.nq_reference import TEST_LENGTH, NQGenerator
from src.rag.retrieval import DPRQuestionEmbedder, Passage
from src.rag.wiki_index import (
    QUERY_MODEL,
    QUERY_REVISION,
    WikiFaissRetriever,
    file_sha256,
)

OUT = Path("data/p13/squad-transfer-nq3-frozen-dpr-2000")
RAW = Path("data/squad")
CTX = "facebook/dpr-ctx_encoder-multiset-base"
SEED, EPOCHS, BATCH, MICRO, LR = 42, 2, 32, 2, 1e-5


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sample_data(train_articles, dev_articles, sizes=(2000, 250, 250)):
    """Disjoint articles, one randomly chosen QA per sampled paragraph."""
    rng = random.Random(SEED)
    articles = list(train_articles)
    rng.shuffle(articles)
    cut = max(1, len(articles) // 8)
    passages, rows = [], {}
    seen_questions, seen_text, seen_ids = set(), set(), set()
    groups = [
        ("train", articles[cut:]),
        ("validation", articles[:cut]),
        ("test", dev_articles),
    ]
    for (split, group), size in zip(groups, sizes, strict=True):
        pool = [(a["title"], p) for a in group for p in a["paragraphs"]]
        rng.shuffle(pool)
        rows[split] = []
        for title, paragraph in pool:
            context = " ".join(paragraph["context"].split())
            if not context or context in seen_text:
                continue
            qa = rng.choice(paragraph["qas"])
            key = " ".join(qa["question"].casefold().split())
            if not key or key in seen_questions or qa["id"] in seen_ids:
                continue
            answers = list(
                dict.fromkeys(a["text"] for a in qa["answers"] if a["text"].strip())
            )
            if not answers:
                continue
            seen_text.add(context)
            seen_questions.add(key)
            seen_ids.add(qa["id"])
            # Window boundaries depend only on the paragraph, never the gold answer.
            words = context.split()
            pid = f"{split}-{len(rows[split])}"
            for start in range(0, len(words), 80):
                passages.append(
                    Passage(
                        title.replace("_", " "),
                        " ".join(words[start : start + 100]),
                        f"{pid}:{start}",
                    )
                )
                if start + 100 >= len(words):
                    break
            rows[split].append(
                {
                    "id": qa["id"],
                    "question": qa["question"],
                    "answers": answers,
                    "paragraph_id": pid,
                }
            )
            if len(rows[split]) == size:
                break
        if len(rows[split]) != size:
            raise ValueError(f"Insufficient distinct {split} questions")
    return rows, passages


@torch.inference_mode()
def build_index(passages, device):
    print(
        "Building the SQuAD index with frozen Multiset DPR (first run downloads the context encoder)"
    )
    model = (
        DPRContextEncoder.from_pretrained(CTX).to(device).eval().requires_grad_(False)
    )
    revision = model.config._commit_hash
    tokenizer = DPRContextEncoderTokenizerFast.from_pretrained(CTX, revision=revision)
    index = faiss.IndexFlatIP(768)
    for i in range(0, len(passages), 32):
        group = passages[i : i + 32]
        tokens = tokenizer(
            [p.title for p in group],
            [p.text for p in group],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        vec = model(**tokens.to(device)).pooler_output.float()
        if not torch.isfinite(vec).all():
            raise ValueError("Invalid context embeddings")
        index.add(vec.cpu().numpy())
    path = OUT / "passages.faiss"
    tmp = OUT / "passages.partial"
    faiss.write_index(index, str(tmp))
    tmp.replace(path)
    return {"context_revision": revision, "index_sha256": file_sha256(path)}


class FrozenRetriever(WikiFaissRetriever):
    def __init__(self, passages, device):
        self.device = device
        self.passages = passages
        self.index = faiss.read_index(str(OUT / "passages.faiss"))
        if (
            self.index.ntotal != len(passages)
            or self.index.metric_type != faiss.METRIC_INNER_PRODUCT
        ):
            raise ValueError("Incorrect SQuAD index")
        self.question_encoder = DPRQuestionEmbedder(
            QUERY_MODEL, device, revision=QUERY_REVISION
        )
        self.question_encoder.encoder.eval().requires_grad_(False)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def evaluate(stage, rows, r, g, config, modes=("baseline",), k=50):
    print(f"\n{stage}: {len(rows)} questions, top-{k}")
    g.model.eval()
    return evaluate_modes(
        OUT / stage, r, g, rows, dict(config, stage=stage), modes, top_k=k
    )


def fit(rows, r, g, config):
    model = g.model.requires_grad_(True)
    if any(p.requires_grad for p in r.question_encoder.encoder.parameters()):
        raise RuntimeError("DPR must remain frozen")
    data = [(x["question"], x["answers"][0]) for x in rows["train"]]
    steps = math.ceil(len(data) / BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0, fused=True)
    scheduler = get_linear_schedule_with_warmup(opt, 0, steps * EPOCHS)
    checkpoint = OUT / "resume.pt"
    history, validations = [], []
    torch.manual_seed(SEED)
    if checkpoint.exists():
        state = load(checkpoint)
        if state["config"] != config:
            raise ValueError("Incompatible training checkpoint")
        model.load_state_dict(state["bart"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history = state["history"]
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["cuda"])
        del state
        if len(history) != scheduler.last_epoch or len(history) > steps * EPOCHS:
            raise ValueError("Invalid training progress")
        print("Restored optimizer step", len(history))
    for epoch in range(1, EPOCHS + 1):
        summary = OUT / f"epoch-{epoch}.json"
        if len(history) > epoch * steps:
            validations.append(read(summary))
            continue
        order = data.copy()
        random.Random(SEED + epoch - 1).shuffle(order)
        model.train()
        for step in range(len(history) - (epoch - 1) * steps, steps):
            batch = order[step * BATCH : (step + 1) * BATCH]
            opt.zero_grad(set_to_none=True)
            total = 0.0
            for j in range(0, len(batch), MICRO):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = loss_batch(batch[j : j + MICRO], r, g) / len(batch)
                loss.backward()
                total += loss.detach().item()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            history.append(
                {
                    "epoch": epoch,
                    "step": step + 1,
                    "nll": total,
                    "lr": scheduler.get_last_lr()[0],
                }
            )
            opt.step()
            scheduler.step()
            if (step + 1) % 20 == 0 or step + 1 == steps:
                atomic_save(
                    checkpoint,
                    {
                        "config": config,
                        "bart": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "history": history,
                        "cpu": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state(),
                    },
                )
                save(OUT / "curve.json", history)
                print(
                    f"Saved epoch {epoch}/{EPOCHS}, step {step + 1}/{steps}, NLL {total:.3f}"
                )
        opt.zero_grad(set_to_none=True)
        if summary.exists():
            validations.append(read(summary))
            continue
        weights = OUT / f"epoch-{epoch}.pt"
        # Reuse the exact checkpoint bytes if interrupted during validation.
        if not weights.exists():
            atomic_save(
                weights, {"bart": model.state_dict(), "epoch": epoch, "config": config}
            )
        else:
            existing = load(weights)
            if existing["config"] != config or existing["epoch"] != epoch:
                raise ValueError("Incompatible validation checkpoint")
            model.load_state_dict(existing["bart"])
            del existing
        digest = file_sha256(weights)
        val = evaluate(
            f"validation-{epoch}",
            rows["validation"],
            r,
            g,
            dict(config, bart_sha256=digest),
            k=K,
        )[0]
        val.update(epoch=epoch, sha256=digest)
        save(summary, val)
        validations.append(val)
    best = max(validations, key=lambda m: (m["correct"], m["f1_percent"]))
    save(OUT / "selection.json", {"epochs": validations, "best": best})
    return best


def report(rows, before, after, best, config):
    def predictions(stage, variant):
        return read(OUT / stage / f"{variant}.json")["predictions"]

    original = predictions("before", "baseline")
    adapted = predictions("after", "baseline")
    transfer = metrics("after_vs_before", adapted, original)
    common = Counter(x["answers"][0] for x in rows["train"]).most_common(1)[0][0]
    frequency = [
        dict(x, prediction=common, em=exact_match(common, x["answers"]), hit=False)
        for x in rows["test"]
    ]
    save(OUT / "frequency.json", frequency)
    simple = metrics("frequency", frequency, adapted)
    simple["passage_text_hit_percent"] = None
    table = [
        dict(before[0], variant="before"),
        dict(transfer, variant="after"),
        *(entry.copy() for entry in after[1:]),
        simple,
    ]
    for i, entry in enumerate(table):
        entry["compared_to"] = "before" if i < 2 else "after"
        entry["paragraph_recall_percent"] = None
        if entry["variant"] == "frequency":
            continue
        records = (
            original
            if i == 0
            else adapted
            if i == 1
            else predictions("after", entry["variant"])
        )
        entry["paragraph_recall_percent"] = (
            100
            * sum(
                any(pid.split(":")[0] == x["paragraph_id"] for pid in x["passage_ids"])
                for x in records
            )
            / len(records)
        )
    save(
        OUT / "results.json",
        {"config": config, "selected_epoch": best["epoch"], "metrics": table},
    )
    with (OUT / "results.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    for entry in table:
        print(
            f"{entry['variant']:12} EM {entry['em_percent']:5.2f}%  F1 {entry['f1_percent']:5.2f}%"
        )


def main():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This experiment requires a BF16-capable CUDA GPU")
    OUT.mkdir(exist_ok=True, parents=True)
    print("Output:", OUT.resolve())
    device = torch.device("cuda")
    faiss.omp_set_num_threads(4)
    paths = [RAW / f"{split}-v1.1.json" for split in ("train", "dev")]
    rows, passages = sample_data(*(read(p)["data"] for p in paths))
    weights = NQ_ROOT / "fit/weights.pt"
    selection = read(NQ_ROOT / "fit/selection.json")
    if selection["best"]["epoch"] != 3 or file_sha256(weights) != selection["sha256"]:
        raise ValueError("Expected verified NQ epoch 3 weights")
    config = {
        "protocol": "squad-transfer-v1",
        "seed": SEED,
        "epochs": EPOCHS,
        "batch": BATCH,
        "microbatch": MICRO,
        "lr": LR,
        "train_k": K,
        "validation_k": K,
        "eval_k": 50,
        "max_length": TEST_LENGTH,
        "nq_epoch3": selection["sha256"],
        "sources": {p.name: file_sha256(p) for p in paths},
        "query": QUERY_MODEL,
        "query_revision": QUERY_REVISION,
        "context": CTX,
        "dpr_frozen": True,
        "passages": len(passages),
        "splits": {k: len(v) for k, v in rows.items()},
    }
    manifest = OUT / "manifest.json"
    if manifest.exists():
        prior = read(manifest)
        if (
            prior["config"] != config
            or read(OUT / "questions.json") != rows
            or file_sha256(OUT / "passages.faiss") != prior["index_sha256"]
            or read(OUT / "passages.json") != [vars(p) for p in passages]
        ):
            raise ValueError("Inputs changed. Refusing to mix experiments.")
    else:
        save(OUT / "questions.json", rows)
        save(OUT / "passages.json", [vars(p) for p in passages])
        prior = dict(build_index(passages, device), config=config)
        save(manifest, prior)
    config = dict(
        config, index=prior["index_sha256"], context_revision=prior["context_revision"]
    )
    r = FrozenRetriever(passages, device)
    g = NQGenerator(device)
    state = load(weights)
    if state["selection"] != selection["best"]:
        raise ValueError("Unexpected NQ checkpoint metadata")
    g.model.load_state_dict(state["bart"])
    del state
    before = evaluate("before", rows["test"], r, g, config)
    selected = OUT / "selection.json"
    best = read(selected)["best"] if selected.exists() else fit(rows, r, g, config)
    checkpoint = OUT / f"epoch-{best['epoch']}.pt"
    if file_sha256(checkpoint) != best["sha256"]:
        raise ValueError("Selected SQuAD weights changed")
    state = load(checkpoint)
    if state["config"] != config or state["epoch"] != best["epoch"]:
        raise ValueError("Mismatched SQuAD checkpoint")
    g.model.load_state_dict(state["bart"])
    del state
    g.model.eval().requires_grad_(False)
    torch.cuda.empty_cache()
    print("Selected SQuAD epoch", best["epoch"])
    after = evaluate(
        "after", rows["test"], r, g, dict(config, bart_sha256=best["sha256"]), MODES
    )
    report(rows, before, after, best, config)
    print("Complete:", (OUT / "results.csv").resolve())


if __name__ == "__main__":
    main()
