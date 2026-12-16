"""Build and search a FAISS index over December 2018 Wiki-DPR passages."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from .retrieval import DPRQuestionEmbedder, Passage

DATASET = "facebook/wiki_dpr"
DATASET_REVISION = "0ae2454140a2d6864475c83f26e6dc9cd4ab9ce4"
QUERY_MODEL = "facebook/dpr-question_encoder-multiset-base"
QUERY_REVISION = "5325e4ee906435291d63046f535476cb3fc60d43"
DIMENSION = 768
HNSW_LINKS = 32
HNSW_CONSTRUCTION = 128
HNSW_SEARCH = 128
INDEX_FILE = "passages.faiss"
PASSAGES_FILE = "passages.json"
MANIFEST_FILE = "manifest.json"


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sample_shard(path: Path, count: int, rng: np.random.Generator):
    """Load sampled passages and vectors in bounded Arrow batches."""
    parquet = pq.ParquetFile(path)
    if count > parquet.metadata.num_rows:
        raise ValueError(f"{path.name} has fewer than {count:,} rows.")
    sampled = np.sort(rng.choice(parquet.metadata.num_rows, count, replace=False))
    offset = cursor = 0
    for batch in parquet.iter_batches(batch_size=2048, columns=["id", "title", "text", "embeddings"]):
        end = offset + len(batch)
        stop = int(np.searchsorted(sampled, end))
        if stop > cursor:
            selected = batch.take(pa.array(sampled[cursor:stop] - offset))
            embeddings = selected.column(selected.schema.get_field_index("embeddings"))
            lengths = pc.list_value_length(embeddings).to_numpy(zero_copy_only=False)
            if embeddings.null_count or not np.all(lengths == DIMENSION):
                raise ValueError(f"Unexpected DPR embedding shape in {path.name}.")
            vectors = np.ascontiguousarray(
                embeddings.flatten().to_numpy(zero_copy_only=False).reshape(-1, DIMENSION),
                dtype=np.float32,
            )
            if not np.isfinite(vectors).all():
                raise ValueError(f"Non-finite DPR embeddings in {path.name}.")
            yield selected.select(["id", "title", "text"]).to_pylist(), vectors
        offset, cursor = end, stop
        if cursor == count:
            break


def build_wiki_index(shards: dict[str, Path], output: Path, count: int, seed: int) -> None:
    if not shards or count < len(shards):
        raise ValueError("Choose at least one passage per shard.")
    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose a new output directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    index = faiss.IndexHNSWFlat(DIMENSION, HNSW_LINKS, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = HNSW_CONSTRUCTION
    index.hnsw.efSearch = HNSW_SEARCH
    rng = np.random.default_rng(seed)
    per_shard, remainder = divmod(count, len(shards))
    passages = []
    ids = set()

    for position, (name, path) in enumerate(shards.items()):
        quota = per_shard + (position < remainder)
        print(f"Indexing {quota:,} passages from {name}", flush=True)
        for rows, vectors in sample_shard(path, quota, rng):
            for row in rows:
                passage_id = str(row["id"])
                if passage_id in ids:
                    raise ValueError(f"Duplicate Wikipedia passage ID {passage_id}.")
                ids.add(passage_id)
                passages.append({"id": passage_id, "title": row["title"], "text": row["text"]})
            index.add(vectors)

    if index.ntotal != count or len(passages) != count:
        raise ValueError("The number of indexed vectors does not match the requested sample.")
    with TemporaryDirectory(dir=output.parent) as staging:
        bundle = Path(staging) / "index"
        bundle.mkdir()
        faiss.write_index(index, str(bundle / INDEX_FILE))
        with (bundle / PASSAGES_FILE).open("w", encoding="utf-8") as stream:
            json.dump(passages, stream, ensure_ascii=False, separators=(",", ":"))
        manifest = {
            "dataset": DATASET,
            "dataset_revision": DATASET_REVISION,
            "shards": list(shards),
            "seed": seed,
            "passage_count": count,
            "embedding_dimension": DIMENSION,
            "embedding_source": "wiki_dpr multiset vectors",
            "query_model": QUERY_MODEL,
            "query_revision": QUERY_REVISION,
            "faiss": {
                "version": faiss.__version__,
                "type": "HNSWFlat",
                "metric": "inner_product",
                "links": HNSW_LINKS,
                "ef_construction": HNSW_CONSTRUCTION,
                "ef_search": HNSW_SEARCH,
            },
            "sha256": {name: file_sha256(bundle / name) for name in (INDEX_FILE, PASSAGES_FILE)},
        }
        (bundle / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        bundle.rename(output)


class WikiFaissRetriever:
    def __init__(self, directory: Path, device: torch.device):
        manifest = json.loads((directory / MANIFEST_FILE).read_text(encoding="utf-8"))
        if (manifest["query_model"], manifest["query_revision"]) != (QUERY_MODEL, QUERY_REVISION):
            raise ValueError("The saved index uses an unexpected DPR question encoder.")
        for name in (PASSAGES_FILE, INDEX_FILE):
            if file_sha256(directory / name) != manifest["sha256"][name]:
                raise ValueError(f"Checksum mismatch for {directory / name}.")
        rows = json.loads((directory / PASSAGES_FILE).read_text(encoding="utf-8"))
        self.passages = tuple(Passage(**row) for row in rows)
        self.index = faiss.read_index(str(directory / INDEX_FILE))
        if (
            not isinstance(self.index, faiss.IndexHNSWFlat)
            or self.index.d != DIMENSION
            or self.index.metric_type != faiss.METRIC_INNER_PRODUCT
            or self.index.ntotal != len(self.passages)
            or self.index.ntotal != manifest["passage_count"]
        ):
            raise ValueError("The FAISS index and passage manifest are inconsistent.")
        self.device = device
        self.question_encoder = DPRQuestionEmbedder(QUERY_MODEL, device, revision=QUERY_REVISION)

    def search(self, query: torch.Tensor, k: int) -> tuple[np.ndarray, np.ndarray]:
        if not 1 <= k <= len(self.passages):
            raise ValueError(f"k must be between 1 and {len(self.passages)}.")
        scores, indices = self.index.search(query.detach().float().cpu().numpy(), k)
        if (indices < 0).any():
            raise RuntimeError("FAISS returned fewer than the requested passages.")
        return scores[0], indices[0]

    @torch.inference_mode()
    def retrieve(self, question: str, k: int) -> tuple[list[Passage], torch.Tensor]:
        query = self.question_encoder.encode(question)
        scores, indices = self.search(query, k)
        passages = [self.passages[index] for index in indices]
        return passages, torch.from_numpy(scores).to(self.device)
