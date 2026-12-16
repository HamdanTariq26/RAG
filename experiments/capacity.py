"""Measure fixed-index retrieval cost and projected training time on training inputs."""

import json
import time
import shutil
import statistics
import platform

import faiss
import numpy as np
import torch
from .data import ROOT, load_data
from src.rag.natural_questions import write_json
from src.rag.evaluation import answer_tokens


def main():
    torch.set_num_threads(2)
    faiss.omp_set_num_threads(2)
    rows, r = load_data("nq", torch.device("cpu"))
    batch = rows["train"][:48]
    start = time.perf_counter()
    queries = np.concatenate(
        [r.question_encoder.encode(row["question"]).numpy() for row in batch]
    )
    encode_seconds = time.perf_counter() - start
    ids = np.arange(len(r.passages))
    rng = np.random.default_rng(42)
    tiny = rng.choice(ids, 10000, replace=False)
    start = time.perf_counter()
    small = faiss.IndexHNSWFlat(768, 32, faiss.METRIC_INNER_PRODUCT)
    small.hnsw.efConstruction = 128
    small.hnsw.efSearch = 128
    small.add(r.index.reconstruct_batch(tiny))
    build = time.perf_counter() - start
    sizes = []
    for index, mapping in ((small, tiny), (r.index, ids)):
        times = []
        for _ in range(5):
            start = time.perf_counter()
            _, result = index.search(queries, 5)
            times.append(time.perf_counter() - start)
        hits = 0
        for row, indices in zip(batch, result):
            texts = [
                " " + " ".join(answer_tokens(r.passages[mapping[j]].text)) + " "
                for j in indices
            ]
            hits += any(
                " " + " ".join(answer_tokens(a)) + " " in t
                for a in row["answers"]
                for t in texts
            )
        sizes.append(
            dict(
                documents=index.ntotal,
                index_bytes=faiss.serialize_index(index).size,
                seconds_per_48=statistics.median(times),
                training_answer_hits=hits,
            )
        )
    b = json.loads((ROOT / "benchmark.json").read_text())
    trial = next(
        t
        for t in b["trials"]
        if t["lr"] == b["lr"] and t["accumulation"] == b["accumulation"]
    )
    write_json(
        ROOT / "capacity.json",
        dict(
            index_trials=sizes,
            query_encode_seconds=encode_seconds,
            small_index_build_seconds=build,
            cached_100k_load_seconds=b["index_load_seconds"],
            train_seconds_per_question=trial["seconds_for_8"] / 8,
            gpu=b["device"],
            gpu_bytes=torch.cuda.get_device_properties(0).total_memory,
            disk_free_bytes=shutil.disk_usage(".").free,
            platform=platform.platform(),
        ),
    )


if __name__ == "__main__":
    main()
