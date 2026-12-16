"""Validate the full held-out prediction sets and compute paired metrics."""

import json
from .full_nq import ROOT, splits
from .evaluate import VARIANTS
from src.rag.evaluation import exact_match, token_f1
from src.rag.natural_questions import write_json, normalize_question
from src.rag.wiki_index import file_sha256


def summarize():
    rows, hashes = splits()
    test = rows["test"]
    train = {normalize_question(x["question"]) for x in rows["train"]}
    weights = file_sha256(ROOT / "fit/weights.pt")
    summary = {}
    for mode in VARIANTS:
        path = ROOT / f"{mode}.json"
        bundle = json.loads(path.read_text(encoding="utf8"))
        config = bundle["config"]
        records = bundle["predictions"]
        if (
            config["variant"] != mode
            or config["split"] != "test"
            or config["k"] != (1 if mode == "k1" else 50)
            or config["protocol"] != "nq-reference-v1"
            or not bundle["complete"]
            or len(records) != len(test)
            or config["checkpoint_sha256"] != weights
            or config["sources"] != hashes
        ):
            raise ValueError(f"Unverified results in {path}")
        for expected, record in zip(test, records):
            if any(expected[k] != record[k] for k in ("id", "question", "answers")):
                raise ValueError("Unpaired test records")
            if record["em"] != exact_match(record["prediction"], expected["answers"]):
                raise ValueError("Inconsistent exact match")
        if mode == "baseline":
            reference = records
        summary[mode] = dict(
            f1_percent=100
            * sum(token_f1(x["prediction"], x["answers"]) for x in records)
            / len(test),
            exact_match_percent=100 * sum(x["em"] for x in records) / len(test),
            hits=sum(x["hit"] for x in records) if mode != "frequency" else None,
            gained=sum(x["em"] and not y["em"] for x, y in zip(records, reference)),
            lost=sum(y["em"] and not x["em"] for x, y in zip(records, reference)),
            predictions_sha256=file_sha256(path),
        )
    write_json(
        ROOT / "results.json",
        dict(
            test_rows=len(test),
            sources=hashes,
            checkpoint=weights,
            train_test_question_overlap=sum(
                normalize_question(x["question"]) in train for x in test
            ),
            metrics=summary,
        ),
    )
