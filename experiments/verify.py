"""Verify the completed artifact chain and record its fingerprints for backup."""

import json
import sys
import platform
from importlib.metadata import distributions
from pathlib import Path

from .data import ROOT
from .evaluate import VARIANTS
from src.rag.natural_questions import write_json
from src.rag.wiki_index import file_sha256


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    evidence = []
    for ds in ("nq", "squad"):
        folder = ROOT / ds
        fit = folder / "fit"
        config = read(fit / "config.json")
        source = Path("data/nq/pilot.json") if ds == "nq" else folder / "questions.json"
        raw = read(source)
        train_ids = set(config["train_ids"])
        validation_ids = set(config["validation_ids"])
        ids = [r["id"] for r in raw["dev"]]
        assert set(ids).isdisjoint(validation_ids | train_ids) and train_ids.isdisjoint(
            validation_ids
        )
        assert {r["id"] for r in raw["train"]} == train_ids | validation_ids
        expected = file_sha256(fit / "weights.pt")
        for mode in VARIANTS:
            pred = read(folder / f"{mode}.json")
            assert pred["complete"] and pred["config"]["checkpoint_sha256"] == expected
            assert [r["id"] for r in pred["predictions"]] == ids
            assert all(
                (r["question"], r["answers"]) == (s["question"], s["answers"])
                for r, s in zip(pred["predictions"], raw["dev"])
            )
        log = (ROOT / "queue" / f"{ds}-fit.log").read_text(encoding="utf8")
        assert "Restored optimizer, models and RNG" in log
        curve = read(fit / "curve.json")
        assert curve[-1]["offset"] == config["epochs"] * len(train_ids)
        evidence.append(
            dict(
                dataset=ds,
                split_sha256=file_sha256(source),
                model_sha256=expected,
                train=len(train_ids),
                validation=len(validation_ids),
                dev=len(ids),
                variants=list(VARIANTS),
            )
        )
    gradients = read(ROOT / "internals.json")["gradient_norms"]
    assert all(v > 0 for v in gradients.values()) and len(gradients) == 36
    files = [
        p
        for p in ROOT.rglob("*")
        if p.is_file()
        and p.suffix in (".json", ".csv", ".log", ".png")
        and p.name
        not in (
            "verification.json",
            "notification.json",
            "failure.log",
            "verify.json",
            "verify.log",
        )
    ]
    write_json(
        ROOT / "verification.json",
        dict(
            sets=evidence,
            python=sys.version,
            platform=platform.platform(),
            installed={
                d.metadata["Name"]: d.version
                for d in distributions()
                if d.metadata["Name"]
            },
            files={p.relative_to(ROOT).as_posix(): file_sha256(p) for p in files},
        ),
    )
    print(
        "Verified training splits, resumed epochs, model hashes, paired dev questions and per-layer gradients."
    )


if __name__ == "__main__":
    main()
