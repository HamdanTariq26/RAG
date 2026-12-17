"""Offline DPR-only checkpoint comparison. Run python -B -m experiments.dpr_comparison."""
import ast
import csv
import os
from collections import Counter
from pathlib import Path

if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
import faiss
import torch
from src.rag.evaluation import answer_tokens
from src.rag.wiki_index import WikiFaissRetriever, file_sha256

INDEX = Path("data/wiki/nq-100k")
TEST = Path("data/nq/raw/nq-test.qa.csv")
FIT = Path("data/p13/nq-reference/fit")
OUT = Path("data/p13/dpr-comparison")


@torch.inference_mode()
def main(*, out=OUT, epochs=(0, 1, 2, 3), extra=None):
    torch.set_num_threads(4)
    faiss.omp_set_num_threads(4)
    with TEST.open(encoding="utf-8-sig", newline="") as f:
        rows = [(q, [" " + " ".join(answer_tokens(a)) + " " for a in ast.literal_eval(ans)])
                for q, ans in csv.reader(f, delimiter="\t")]
    if len(rows) != 3610:
        raise ValueError("Expected all 3,610 NQ test questions")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    r = WikiFaissRetriever(INDEX, device)
    if r.index.ntotal != 100000:
        raise ValueError("Expected the 100K passage index")
    e = r.question_encoder
    docs = torch.from_numpy(r.index.reconstruct_n(0, r.index.ntotal)).to(device)
    texts = [" " + " ".join(answer_tokens(p.text)) + " " for p in r.passages]
    fingerprint = file_sha256(INDEX / "manifest.json")
    test_hash = file_sha256(TEST)
    out.mkdir(parents=True, exist_ok=True)
    metrics = []
    checkpoints = list(epochs)
    if extra is not None:
        checkpoints.append(None)
    for epoch in checkpoints:
        if epoch is None:
            label = extra(e)
        elif epoch == 0:
            label = "pretrained"
        else:
            label = f"epoch-{epoch}"
            state = torch.load(FIT / (label + ".pt"), map_location="cpu",
                               weights_only=True, mmap=True)
            if (state["selection"]["epoch"] != epoch
                    or state["config"]["index"] != fingerprint
                    or state["config"]["sources"]["test"] != test_hash):
                raise ValueError("Checkpoint does not match epoch, index or test split")
            e.encoder.load_state_dict(state["query"])
            del state
        e.encoder.eval()
        print(f"Evaluating {label} on {len(rows)} questions ({device})", flush=True)
        queries = []
        exact = []
        for start in range(0, len(rows), 32):
            batch = [q for q, _ in rows[start:start+32]]
            tokens = e.tokenizer(batch, padding=True, truncation=True,
                                 max_length=128, return_tensors="pt").to(device)
            q = e.encoder(**tokens).pooler_output.float()
            queries.append(q.cpu())
            exact.extend((q @ docs.T).topk(50).indices.cpu().tolist())
        q = torch.cat(queries)
        n = len(rows)
        unit = torch.nn.functional.normalize(q.double())
        cosine = (unit.sum(0).square().sum().item() - n) / (n * (n - 1))
        ann = r.index.search(q.numpy(), 50)[1].tolist()
        for method, ids in [("FAISS", ann), ("exact", exact)]:
            assert all(min(js) >= 0 and len(set(js)) == 50 for js in ids)
            ranks = [next((i for i, j in enumerate(js, 1)
                           if any(a in texts[j] for a in aliases)), 0)
                     for (_, aliases), js in zip(rows, ids, strict=True)]
            top = Counter(js[0] for js in ids)
            j, count = top.most_common(1)[0]
            entry = dict(checkpoint=label, search=method, questions=n,
                         **{f"hits_at_{k}": sum(0 < x <= k for x in ranks)
                            for k in (1, 5, 10, 20, 50)},
                         unique_top1=len(top), unique_top50=len(set().union(*ids)),
                         mean_pair_cosine=cosine, most_common_id=r.passages[j].id,
                         title=r.passages[j].title, occurrences=count)
            metrics.append(entry)
            print(entry, flush=True)
            with (out / f"{label}-{method}.csv").open("w", newline="", encoding="utf8") as f:
                w = csv.writer(f)
                w.writerow(["test_id", "first_answer_rank_0_if_absent", "top1_id"])
                w.writerows((f"test-{i}", rank, r.passages[js[0]].id)
                            for i, (rank, js) in enumerate(zip(ranks, ids)))
    with (out / "summary.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=metrics[0].keys())
        writer.writeheader()
        writer.writerows(metrics)
    return metrics


if __name__ == "__main__":
    main()
