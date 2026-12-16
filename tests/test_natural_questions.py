import csv

import pytest

from src.rag.natural_questions import build_pilot, read_questions


def write_questions(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, delimiter="\t").writerows(rows)
    return path


def test_sample_keeps_aliases_and_excludes_dev_questions_from_train(tmp_path):
    train = write_questions(tmp_path / "train.csv", [
        ("Who first walked on the Moon?", "['Neil Armstrong']"),
        ("WHO first walked on the Moon", "['Armstrong']"),
        ("where  is Everest?", "['Nepal', 'China']"),
        ("What is the largest ocean?", "['Pacific Ocean']"),
    ])
    dev = write_questions(tmp_path / "dev.csv", [
        ("Where is Everest", "['Nepal']"),
        ("Who discovered penicillin?", "['Alexander Fleming']"),
    ])
    options = {"train_size": 2, "dev_size": 1, "seed": 42}
    pilot = build_pilot(train, dev, **options)

    assert pilot == build_pilot(train, dev, **options)
    assert pilot["train_overlap_removed"] == 1
    assert all("everest" not in row["question"].lower() for row in pilot["train"])
    assert {row["id"] for row in pilot["train"]}.isdisjoint(row["id"] for row in pilot["dev"])
    moon = next(row for row in pilot["train"] if "Moon" in row["question"])
    assert moon["answers"] == ("Neil Armstrong", "Armstrong")


def test_rejects_an_invalid_answer_list(tmp_path):
    path = write_questions(tmp_path / "invalid.csv", [("question", "{'answer': 1}")])
    with pytest.raises(ValueError, match="expected a list of answer strings"):
        read_questions(path)
