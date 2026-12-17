"""python -B -u -m experiments.compare_rag_dpr

Swap only DPR query weights. Keep the Multiset index, tokenizer and scoring
fixed. This measures compatibility with this index, not published RAG accuracy.
"""

import csv
import json
from pathlib import Path
from zipfile import is_zipfile

import torch
from huggingface_hub import hf_hub_download

from experiments.dpr_comparison import FIT, INDEX, TEST
from experiments.dpr_comparison import main as benchmark
from src.rag.wiki_index import QUERY_MODEL, QUERY_REVISION, file_sha256

REPO = "facebook/rag-sequence-nq"
OUT = Path("data/p13/dpr-rag-nq-vs-multiset-100k")
DEPTHS = (1, 5, 10, 20, 50)


def question_weights(bundle, expected):
    """Accept only a complete DPR encoder. Ignore legacy BERT buffers and pooler."""
    for prefix in ("rag.question_encoder.", "question_encoder.", ""):
        query = {k[len(prefix) :]: v for k, v in bundle.items() if k.startswith(prefix)}
        if not expected.issubset(query):
            continue
        unused = set(query) - expected
        unused -= {
            "question_encoder.bert_model.embeddings.position_ids",
            "question_encoder.bert_model.embeddings.token_type_ids",
            "question_encoder.bert_model.pooler.dense.weight",
            "question_encoder.bert_model.pooler.dense.bias",
        }
        if unused:
            raise ValueError(f"Unexpected encoder keys: {sorted(unused)[:5]}")
        return {k: query[k] for k in expected}
    sample = [k for k in bundle if "question_encoder" in k][:4]
    raise ValueError(f"No complete DPR state found. Example keys: {sample}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = OUT / "manifest.json"
    previous = (
        json.loads(manifest.read_text(encoding="utf8")) if manifest.exists() else {}
    )
    print("Locating Facebook RAG-Sequence-NQ (first download ~2.06 GB)...", flush=True)
    path = Path(
        hf_hub_download(
            REPO, "pytorch_model.bin", revision=previous.get("revision", "main")
        )
    )
    info = {
        "repo": REPO,
        "revision": path.parent.name,
        "checkpoint_sha256": file_sha256(path),
        "pretrained": QUERY_MODEL,
        "pretrained_revision": QUERY_REVISION,
        "epoch3_sha256": file_sha256(FIT / "epoch-3.pt"),
        "index": file_sha256(INDEX / "manifest.json"),
        "test": file_sha256(TEST),
    }
    if previous and previous != info:
        raise ValueError(
            "Comparison inputs changed. Preserve the previous output directory."
        )

    def install_released_encoder(embedder):
        # Some older PyTorch releases used the pre-zip format, without mmap.
        bundle = torch.load(
            path, weights_only=True, map_location="cpu", mmap=is_zipfile(path)
        )
        weights = question_weights(bundle, set(embedder.encoder.state_dict()))
        embedder.encoder.load_state_dict(weights, strict=True)
        embedder.encoder.requires_grad_(False).eval()
        print(f"Loaded {len(weights)} DPR tensors from {REPO} @ {info['revision']}")
        return "rag-sequence-nq"

    metrics = benchmark(out=OUT, epochs=(0, 3), extra=install_released_encoder)
    if len(metrics) != 6 or any(m["questions"] != 3610 for m in metrics):
        raise ValueError("Incomplete checkpoint comparison")
    manifest.write_text(json.dumps(info, indent=2), encoding="utf8")
    table = []
    print(
        "\nEncoder            Search    Hit@1   Hit@5  Hit@10  Hit@20  Hit@50   Top1 IDs"
    )
    for m in metrics:
        rates = {
            f"hit_at_{k}_pct": 100 * m[f"hits_at_{k}"] / m["questions"] for k in DEPTHS
        }
        table.append({**m, **rates})
        print(
            f"{m['checkpoint']:<19}{m['search']:<7}"
            + "".join(f"{v:7.2f}%" for v in rates.values())
            + f"{m['unique_top1']:10d}"
        )
    with (OUT / "comparison.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    print("Saved:", (OUT / "comparison.csv").resolve())


if __name__ == "__main__":
    main()
