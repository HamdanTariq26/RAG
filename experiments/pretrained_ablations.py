"""Paired Open-NQ evaluation only. Run python -B -u -m experiments.pretrained_ablations."""

import csv
import json
import random
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.rag.evaluation import answer_tokens, exact_match, token_f1

OUT = Path("data/p13/nq-epoch3-pretrained-dpr-250-seed42")
MODES = ("baseline", "k1", "bm25", "short", "untitled", "random")
N = 250
SEED = 42


def save(path, value):
    # Stage beside the destination so snapshots inherit the output folder's ACLs.
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf8", delete=False) as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
    Path(f.name).replace(path)


def subset(test):
    if len(test) != 3610 or len({x["id"] for x in test}) != len(test):
        raise ValueError("Expected 3,610 distinct Open-NQ test IDs")
    return random.Random(SEED).sample(test, N)


def resume(path, config, rows):
    if not path.exists():
        return []
    saved = json.loads(path.read_text(encoding="utf8"))
    records = saved["predictions"]
    if saved["config"] != config or len(records) > len(rows):
        raise ValueError(f"Incompatible saved run: {path}")
    for rec, row in zip(records, rows):
        if (
            any(rec[key] != row[key] for key in ("id", "question", "answers"))
            or len(set(rec["passage_ids"])) != config["k"]
            or rec["em"] != exact_match(rec["prediction"], row["answers"])
        ):
            raise ValueError(f"Invalid or unpaired prediction in {path}")
    return records


def metrics(mode, records, baseline):
    n = len(records)
    if n != N or [x["id"] for x in records] != [x["id"] for x in baseline]:
        raise ValueError("Incomplete or mismatched comparison")
    wins = sum(x["em"] and not y["em"] for x, y in zip(records, baseline))
    losses = sum(y["em"] and not x["em"] for x, y in zip(records, baseline))
    correct = sum(x["em"] for x in records)
    return {
        "variant": mode,
        "questions": n,
        "correct": correct,
        "em_percent": 100 * correct / n,
        "f1_percent": 100
        * sum(token_f1(x["prediction"], x["answers"]) for x in records)
        / n,
        "passage_text_hit_percent": 100 * sum(x["hit"] for x in records) / n,
        "gained": wins,
        "lost": losses,
        "em_delta_points": 100 * (wins - losses) / n,
    }


def main():
    import torch

    from experiments.full_nq import INDEX, ROOT, splits
    from src.rag.nq_reference import TEST_LENGTH, NQGenerator
    from src.rag.wiki_index import (
        QUERY_MODEL,
        QUERY_REVISION,
        WikiFaissRetriever,
        file_sha256,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("This evaluation requires CUDA")
    torch.manual_seed(SEED)
    data, hashes = splits()
    rows = subset(data["test"])
    weights = ROOT / "fit/weights.pt"
    selection = json.loads((ROOT / "fit/selection.json").read_text(encoding="utf8"))
    digest = file_sha256(weights)
    if selection["best"]["epoch"] != 3 or digest != selection["sha256"]:
        raise ValueError("Expected verified epoch 3 BART weights")
    state = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    cfg = state["config"]
    index_hash = file_sha256(INDEX / "manifest.json")
    if (
        state["selection"] != selection["best"]
        or hashes != cfg["sources"]
        or index_hash != cfg["index"]
        or cfg["protocol"] != "nq-reference-v1"
    ):
        raise ValueError("Checkpoint, data or index mismatch")
    manifest = {
        "seed": SEED,
        "split": "test",
        "test_sha256": hashes["test"],
        "index": index_hash,
        "ids": [x["id"] for x in rows],
        "checkpoint_sha256": digest,
        "bart_epoch": 3,
        "question_encoder": QUERY_MODEL,
        "revision": QUERY_REVISION,
        "max_length": TEST_LENGTH,
        "decoding": "greedy thorough",
        "weighting": "pretrained DPR dot product",
        "variants": list(MODES),
        "protocol": "paired-pretrained-v1",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "manifest.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf8")) != manifest:
            raise ValueError("Existing output directory belongs to another experiment")
    else:
        save(path, manifest)
    print("Output:", OUT.resolve(), flush=True)
    device = torch.device("cuda")
    r = WikiFaissRetriever(INDEX, device)
    r.question_encoder.encoder.eval().requires_grad_(False)
    g = NQGenerator(device)
    g.model.load_state_dict(state["bart"])
    del state
    g.model.eval().requires_grad_(False)
    table = evaluate_modes(OUT, r, g, rows, manifest, MODES)
    save(OUT / "results.json", {"config": manifest, "metrics": table})
    with (OUT / "results.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    print("Complete:", (OUT / "results.csv").resolve())


def evaluate_modes(directory, r, g, rows, manifest, modes, top_k=50):
    """Run paired variants on a frozen generator and a fixed retrieval corpus."""
    import torch

    from experiments.evaluate import RetrievalPolicy
    from src.rag.nq_reference import question_text
    from src.rag.sequence import marginal_log_probs

    if (
        len(rows) != N
        or len({row["id"] for row in rows}) != N
        or modes[0] != "baseline"
    ):
        raise ValueError("Expected a baseline first and 250 unique questions")
    directory.mkdir(parents=True, exist_ok=True)
    policy = RetrievalPolicy(directory, r)
    table = []
    baseline = []
    try:
        with torch.inference_mode():
            for mode in modes:
                k = 1 if mode == "k1" else top_k
                config = dict(
                    manifest,
                    variant=mode,
                    k=k,
                    passage_words=50 if mode == "short" else None,
                )
                path = directory / f"{mode}.json"
                records = resume(path, config, rows)
                print(f"{mode}: {len(records)}/{N}", flush=True)
                for i, row in enumerate(rows[len(records) :], start=len(records)):
                    passages, scores = policy.retrieve(row, mode, k)
                    ids = [p.id for p in passages]
                    if len(ids) != k or len(set(ids)) != k:
                        raise ValueError("Missing or duplicate passages")
                    if (
                        mode in ("short", "untitled")
                        and ids != baseline[i]["passage_ids"]
                    ):
                        raise ValueError(
                            "Passage IDs changed in a generator-only ablation"
                        )
                    if mode == "short":
                        passages = [
                            replace(p, text=" ".join(p.text.split()[:50]))
                            for p in passages
                        ]
                    if mode == "untitled":
                        passages = [replace(p, title="") for p in passages]
                    _, decoded = question_text(r.question_encoder, [row["question"]])
                    texts, per = g.score_candidates(decoded[0], passages)
                    marginal = marginal_log_probs(scores, per)
                    if not torch.isfinite(marginal).all():
                        raise ValueError("Non-finite candidate scores")
                    candidates = [
                        {"text": texts[j], "score": marginal[j].item()}
                        for j in marginal.argsort(descending=True).tolist()
                    ]
                    prediction = candidates[0]["text"]
                    aliases = [
                        " " + " ".join(answer_tokens(a)) + " " for a in row["answers"]
                    ]
                    hit = any(
                        a in text
                        for p in passages
                        for text in [" " + " ".join(answer_tokens(p.text)) + " "]
                        for a in aliases
                    )
                    records.append(
                        dict(
                            row,
                            prediction=prediction,
                            passage_ids=ids,
                            candidates=candidates,
                            hit=hit,
                            em=exact_match(prediction, row["answers"]),
                        )
                    )
                    if len(records) % 10 == 0 or len(records) == N:
                        save(
                            path,
                            {
                                "config": config,
                                "predictions": records,
                                "complete": len(records) == N,
                            },
                        )
                        print(
                            f"{mode}: saved {len(records)}/{N}, "
                            f"EM {100 * sum(x['em'] for x in records) / len(records):.2f}%",
                            flush=True,
                        )
                if mode == "baseline":
                    baseline = records
                table.append(metrics(mode, records, baseline))
                print(table[-1], flush=True)
    finally:
        policy.db.close()
    return table


if __name__ == "__main__":
    main()
