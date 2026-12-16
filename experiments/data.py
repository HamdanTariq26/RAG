"""Deterministic SQuAD open-domain pilot and persistent DPR passage index."""

import json
import random
from pathlib import Path

import faiss
import torch
from torch.utils.data import Dataset

from src.rag.natural_questions import write_json
from src.rag.retrieval import DPRQuestionEmbedder, DPRRetriever, Passage, QUESTION_MODEL
from src.rag.wiki_index import WikiFaissRetriever, file_sha256

ROOT = Path("data/p13")
SQUAD = ROOT / "squad"


class Questions(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def prepare_squad():
    SQUAD.mkdir(parents=True, exist_ok=True)
    rows = {}
    passages = []
    for split, budget in (("train", 512), ("dev", 100)):
        raw = Path(f"data/squad/{split}-v1.1.json")
        articles = json.loads(raw.read_text(encoding="utf8"))["data"]
        paragraphs = [
            (article["title"], paragraph)
            for article in articles
            for paragraph in article["paragraphs"]
        ]
        random.Random(42).shuffle(paragraphs)
        examples = []
        for title, paragraph in paragraphs[:budget]:
            pid = f"{split}-{len(passages)}"
            passages.append(
                dict(id=pid, title=title.replace("_", " "), text=paragraph["context"])
            )
            qa = paragraph["qas"][0]
            examples.append(
                dict(
                    id=qa["id"],
                    question=qa["question"],
                    answers=list(dict.fromkeys(a["text"] for a in qa["answers"])),
                    evidence_id=pid,
                )
            )
        rows[split] = examples
    write_json(SQUAD / "questions.json", rows)
    write_json(SQUAD / "passages.json", passages)
    module = DPRRetriever([Passage(**p) for p in passages], torch.device("cuda"))
    vectors = module.passage_vectors.cpu().numpy()
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(SQUAD / "passages.faiss"))
    write_json(
        SQUAD / "manifest.json",
        {
            p.name: file_sha256(p)
            for p in (
                SQUAD / "questions.json",
                SQUAD / "passages.faiss",
                SQUAD / "passages.json",
                Path("data/squad/train-v1.1.json"),
                Path("data/squad/dev-v1.1.json"),
            )
        },
    )


class SquadRetriever(WikiFaissRetriever):
    def __init__(self, device):
        manifest = json.loads((SQUAD / "manifest.json").read_text())
        for name in ("passages.json", "passages.faiss", "questions.json"):
            if file_sha256(SQUAD / name) != manifest[name]:
                raise ValueError(f"SQuAD fingerprint mismatch for {name}")
        self.passages = tuple(
            Passage(**row)
            for row in json.loads((SQUAD / "passages.json").read_text(encoding="utf8"))
        )
        self.index = faiss.read_index(str(SQUAD / "passages.faiss"))
        self.device = device
        self.question_encoder = DPRQuestionEmbedder(QUESTION_MODEL, device)


def load_data(name, device):
    if name == "nq":
        source = Path("data/nq/pilot.json")
        retriever = WikiFaissRetriever(Path("data/wiki/nq-100k"), device)
    elif name == "squad":
        source = SQUAD / "questions.json"
        retriever = SquadRetriever(device)
    else:
        raise ValueError(name)
    return json.loads(source.read_text(encoding="utf8")), retriever


if __name__ == "__main__":
    prepare_squad()
