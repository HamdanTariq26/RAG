"""Load and sample the official DPR Natural Questions QA splits."""

import ast
import csv
import hashlib
import json
import random
import shutil
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

DPR_QA_ROOT = "https://dl.fbaipublicfiles.com/dpr/data/retriever"
DPR_QA_URLS = {split: f"{DPR_QA_ROOT}/nq-{split}.qa.csv" for split in ("train", "dev")}


@dataclass(frozen=True)
class QAExample:
    id: str
    question: str
    answers: tuple[str, ...]


def download_if_missing(url: str, path: Path) -> None:
    if path.is_file():
        return
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        with urlopen(url, timeout=60) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
        temporary.replace(path)


def write_json(path: Path, value) -> None:
    with TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        with temporary.open("w", encoding="utf-8", newline="\n") as output:
            json.dump(value, output, ensure_ascii=False, indent=2)
            output.write("\n")
        temporary.replace(path)


def normalize_question(question: str) -> str:
    normalized = unicodedata.normalize("NFKC", question).casefold()
    return " ".join(normalized.split()).rstrip("?").rstrip()


def read_questions(path: Path) -> dict[str, QAExample]:
    """Group duplicate question strings while keeping their answer aliases."""
    examples = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, delimiter="\t")
        for row in rows:
            if not row:
                continue
            location = f"{path}:{rows.line_num}"
            if len(row) != 2:
                raise ValueError(f"{location}: expected a question and an answer list.")
            question = row[0].strip()
            key = normalize_question(question)
            if not key:
                raise ValueError(f"{location}: empty question.")

            try:
                answers = ast.literal_eval(row[1])
            except (SyntaxError, ValueError) as error:
                raise ValueError(f"{location}: invalid answer list.") from error
            if not isinstance(answers, list) or any(not isinstance(answer, str) for answer in answers):
                raise ValueError(f"{location}: expected a list of answer strings.")

            aliases = tuple(answer.strip() for answer in answers if answer.strip())
            if not aliases:
                continue
            previous = examples.get(key)
            if previous is not None:
                question = previous.question
                aliases = previous.answers + aliases
            question_id = hashlib.sha256(key.encode("utf-8")).hexdigest()
            examples[key] = QAExample(question_id, question, tuple(dict.fromkeys(aliases)))
    return examples


def build_pilot(
    train_file: Path,
    dev_file: Path,
    *,
    train_size: int = 200,
    dev_size: int = 100,
    seed: int = 42,
) -> dict:
    """Sample independent splits and keep the official dev examples held out."""
    train = read_questions(train_file)
    dev = read_questions(dev_file)
    overlap = train.keys() & dev.keys()
    train_keys = sorted(train.keys() - overlap)
    dev_keys = sorted(dev)

    if not 1 <= train_size <= len(train_keys):
        raise ValueError(f"Train size must be between 1 and {len(train_keys)} after deduplication.")
    if not 1 <= dev_size <= len(dev_keys):
        raise ValueError(f"Dev size must be between 1 and {len(dev_keys)} after deduplication.")

    def sample(rows, keys, size):
        return [asdict(rows[key]) for key in random.Random(seed).sample(keys, size)]

    sources = {}
    for split, path in (("train", train_file), ("dev", dev_file)):
        with path.open("rb") as stream:
            sources[split] = {
                "file": path.name,
                "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
            }

    return {
        "seed": seed,
        "sources": sources,
        "eligible": {"train": len(train_keys), "dev": len(dev_keys)},
        "train_overlap_removed": len(overlap),
        "train": sample(train, train_keys, train_size),
        "dev": sample(dev, dev_keys, dev_size),
    }
