"""Paired retrieval and generator-input ablations with per-question evidence."""

import argparse
import hashlib
import json
import random
import re
import sqlite3
from collections import Counter
from dataclasses import replace

import numpy as np
import torch

from src.rag.evaluation import answer_tokens, exact_match
from src.rag.generation import BartGenerator
from src.rag.natural_questions import write_json
from src.rag.sequence import marginal_log_probs
from src.rag.wiki_index import file_sha256

from .data import ROOT, load_data

VARIANTS = ("baseline", "k1", "bm25", "short", "untitled", "random", "frequency")


class RetrievalPolicy:
    def __init__(self, directory, retriever):
        self.r = retriever
        self.db = sqlite3.connect(directory / "bm25.sqlite")
        with self.db:
            self.db.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS corpus USING fts5(title,text)"
            )
            if not self.db.execute("SELECT rowid FROM corpus LIMIT 1").fetchone():
                self.db.executemany(
                    "INSERT INTO corpus(rowid,title,text) VALUES(?,?,?)",
                    (
                        (i + 1, p.title, p.text)
                        for i, p in enumerate(retriever.passages)
                    ),
                )

    def retrieve(self, row, mode, k):
        if mode not in ("bm25", "random"):
            return self.r.retrieve(row["question"], k)
        seed = hashlib.sha256(("42" + row["id"]).encode()).digest()
        rng = random.Random(seed)
        ids = []
        if mode == "bm25":
            tokens = re.findall(r"\w+", row["question"])
            if tokens:
                query = " OR ".join('"' + token + '"' for token in tokens)
                ids = [
                    i - 1
                    for (i,) in self.db.execute(
                        "SELECT rowid FROM corpus WHERE corpus MATCH ? ORDER BY rank,rowid LIMIT ?",
                        (query, k),
                    )
                ]
        if mode == "bm25" and len(ids) < k:
            # Documents without a matching term tie at zero BM25.
            ids.extend(
                i for i in range(min(len(self.r.passages), 2 * k)) if i not in ids
            )
            ids = ids[:k]
        while len(ids) < k:
            i = rng.randrange(len(self.r.passages))
            if i not in ids:
                ids.append(i)
        vectors = torch.from_numpy(
            self.r.index.reconstruct_batch(np.array(ids, dtype=np.int64))
        ).to(self.r.device)
        scores = vectors @ self.r.question_encoder.encode(row["question"])[0]
        return [self.r.passages[i] for i in ids], scores


@torch.inference_mode()
def evaluate(dataset):
    directory = ROOT / dataset
    full = dataset == "nq-full"
    if full:
        from .full_nq import INDEX, WikiFaissRetriever, splits
        from .full_nq import ROOT as full_directory

        directory = full_directory
        from src.rag.nq_reference import TEST_LENGTH, NQGenerator, question_text

        rows, hashes = splits()
        r = WikiFaissRetriever(INDEX, torch.device("cuda"))
    else:
        rows, r = load_data(dataset, torch.device("cuda"))
    evaluation = rows["test" if full else "dev"]
    weights = directory / "fit/weights.pt"
    state = torch.load(weights, map_location="cpu", weights_only=True)
    g = NQGenerator(r.device) if full else BartGenerator(r.device)
    g.model.load_state_dict(state["bart"])
    r.question_encoder.encoder.load_state_dict(state["query"])
    if full:
        cfg = state["config"]
        selected = json.loads((directory / "fit/selection.json").read_text())
        if (
            cfg.get("protocol") != "nq-reference-v1"
            or state["selection"] != selected["best"]
            or file_sha256(weights) != selected["sha256"]
        ):
            raise ValueError("Unexpected test checkpoint")
        if hashes != cfg["sources"] or cfg["index"] != file_sha256(
            INDEX / "manifest.json"
        ):
            raise ValueError("Dataset or index changed after training")
        train_ids = {row["id"] for row in rows["train"]}
    else:
        train_ids = set(state["config"]["train_ids"])
    assert train_ids.isdisjoint(row["id"] for row in evaluation)
    common = Counter(
        row["answers"][0] for row in rows["train"] if row["id"] in train_ids
    ).most_common(1)[0][0]
    del state
    policy = RetrievalPolicy(directory, r)
    fingerprint = file_sha256(weights)
    for mode in VARIANTS:
        path = directory / f"{mode}.json"
        config = {
            "dataset": dataset,
            "variant": mode,
            "seed": 42,
            "checkpoint_sha256": fingerprint,
            "k": 1 if mode == "k1" else (50 if full else 5),
            "reference_input": True,
            "decoding": "greedy thorough",
            "max_new_tokens": 24,
            "precision": "float32",
            "generator_passage_words": 50 if mode == "short" else None,
        }
        if full:
            config.pop("max_new_tokens")
            config.update(
                split="test",
                sources=hashes,
                index=cfg["index"],
                max_length=TEST_LENGTH,
                protocol=cfg["protocol"],
            )
        records = []
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf8"))
            if saved["config"] != config:
                raise ValueError(f"Stale config at {path}")
            records = saved["predictions"]
            assert [x["id"] for x in records] == [
                x["id"] for x in evaluation[: len(records)]
            ]
        for row in evaluation[len(records) :]:
            passages = []
            candidates = []
            prediction = common
            if mode != "frequency":
                passages, scores = policy.retrieve(row, mode, config["k"])
                if len({p.id for p in passages}) != config["k"]:
                    raise ValueError("Missing or duplicate retrieved passage IDs")
                if mode == "short":
                    passages = [
                        replace(p, text=" ".join(p.text.split()[:50])) for p in passages
                    ]
                if mode == "untitled":
                    passages = [replace(p, title="") for p in passages]
                question = row["question"]
                if full:
                    _, decoded = question_text(r.question_encoder, [question])
                    question = decoded[0]
                texts, per = g.score_candidates(question, passages)
                marginal = marginal_log_probs(scores, per)
                if not torch.isfinite(marginal).all():
                    raise ValueError("Non-finite candidate score")
                candidates = [
                    {"text": texts[i], "score": marginal[i].item()}
                    for i in marginal.argsort(descending=True).tolist()
                ]
                prediction = candidates[0]["text"]
            aliases = [" " + " ".join(answer_tokens(a)) + " " for a in row["answers"]]
            hit = any(
                a in " " + " ".join(answer_tokens(p.text)) + " "
                for p in passages
                for a in aliases
            )
            records.append(
                {
                    "id": row["id"],
                    "question": row["question"],
                    "answers": row["answers"],
                    "prediction": prediction,
                    "hit": hit,
                    "em": exact_match(prediction, row["answers"]),
                    "passage_ids": [p.id for p in passages],
                    "candidates": candidates,
                }
            )
            if full and len(records) % 25 and len(records) != len(evaluation):
                continue
            write_json(
                path,
                {
                    "config": config,
                    "predictions": records,
                    "complete": len(records) == len(evaluation),
                },
            )
        print(dataset, mode, len(records), sum(x["em"] for x in records), flush=True)
    policy.db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("nq", "squad", "nq-full"))
    evaluate(parser.parse_args().dataset)
