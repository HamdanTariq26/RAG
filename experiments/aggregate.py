"""Recompute comparative results from complete aligned prediction files."""

import csv
import json
from collections import Counter
from .data import ROOT
from .evaluate import VARIANTS
from src.rag.evaluation import exact_match
from src.rag.natural_questions import write_json
from src.rag.wiki_index import file_sha256


def main():
    results = []
    for ds in ("nq", "squad"):
        errors = {}
        reference = None
        evidence = {}
        if ds == "squad":
            split = json.loads(
                (ROOT / ds / "questions.json").read_text(encoding="utf8")
            )
            evidence = {q["id"]: q["evidence_id"] for q in split["dev"]}
        for mode in VARIANTS:
            path = ROOT / ds / f"{mode}.json"
            artifact = json.loads(path.read_text(encoding="utf8"))
            predictions = artifact["predictions"]
            ids = [p["id"] for p in predictions]
            assert artifact["complete"] and len(set(ids)) == len(ids)
            if reference is None:
                reference = predictions
            assert ids == [p["id"] for p in reference]
            assert all(
                p["em"] == exact_match(p["prediction"], p["answers"])
                for p in predictions
            )
            correct = sum(p["em"] for p in predictions)
            gained = sum(
                p["em"] and not b["em"] for p, b in zip(predictions, reference)
            )
            lost = sum(b["em"] and not p["em"] for p, b in zip(predictions, reference))
            results.append(
                dict(
                    dataset=ds,
                    variant=mode,
                    questions=len(ids),
                    exact_match_percent=correct * 100 / len(ids),
                    retrieval_hit_percent=sum(p["hit"] for p in predictions)
                    * 100
                    / len(ids)
                    if mode != "frequency"
                    else None,
                    annotated_evidence_recall_percent=100
                    * sum(evidence[p["id"]] in p["passage_ids"] for p in predictions)
                    / len(ids)
                    if evidence and mode != "frequency"
                    else None,
                    correct_answer_in_candidates=sum(
                        any(
                            exact_match(c["text"], p["answers"])
                            for c in p["candidates"]
                        )
                        for p in predictions
                    )
                    if mode != "frequency"
                    else None,
                    gained=gained,
                    lost=lost,
                    predictions=str(path),
                    sha256=file_sha256(path),
                )
            )
            errors[mode] = {}
            for label, group in (
                (
                    "wrong_with_answer_string",
                    [p for p in predictions if not p["em"] and p["hit"]],
                ),
                (
                    "wrong_without_answer_string",
                    [p for p in predictions if not p["em"] and not p["hit"]],
                ),
            ):
                errors[mode][label] = dict(count=len(group), examples=group[:3])
            errors[mode]["most_common_predictions"] = Counter(
                p["prediction"] for p in predictions
            ).most_common(5)
        write_json(ROOT / ds / "errors.json", errors)
    with (ROOT / "results.csv").open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
