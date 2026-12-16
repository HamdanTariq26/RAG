import faiss
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from src.rag import wiki_index


def test_saved_index_keeps_passage_ids_aligned_with_scores(tmp_path, monkeypatch):
    vectors = np.zeros((3, wiki_index.DIMENSION), dtype=np.float32)
    vectors[:, 0] = [1, 3, 2]
    path = tmp_path / "wiki.parquet"
    pq.write_table(pa.table({
        "id": ["a", "b", "c"],
        "title": ["A", "B", "C"],
        "text": ["alpha", "beta", "gamma"],
        "embeddings": pa.array(vectors.tolist(), type=pa.list_(pa.float32())),
    }), path)

    class FakeQuestionEncoder:
        def __init__(self, *args, **kwargs):
            pass

        def encode(self, question):
            query = torch.zeros(1, wiki_index.DIMENSION)
            query[0, 0] = 1.0
            return query

    monkeypatch.setattr(wiki_index, "DPRQuestionEmbedder", FakeQuestionEncoder)
    output = tmp_path / "index"
    wiki_index.build_wiki_index({"test": path}, output, count=3, seed=42)
    retriever = wiki_index.WikiFaissRetriever(output, torch.device("cpu"))
    passages, scores = retriever.retrieve("test", k=3)

    assert retriever.index.metric_type == faiss.METRIC_INNER_PRODUCT
    assert [passage.id for passage in passages] == ["b", "c", "a"]
    torch.testing.assert_close(scores, torch.tensor([3.0, 2.0, 1.0]))

    (output / wiki_index.PASSAGES_FILE).write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        wiki_index.WikiFaissRetriever(output, torch.device("cpu"))
