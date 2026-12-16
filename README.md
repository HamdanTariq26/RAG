RAG

## Natural Questions pilot

From the repository root, run with the project Python environment.

```powershell
.\.venv\Scripts\python.exe -B prepare_nq_pilot.py
.\.venv\Scripts\python.exe -B -m pytest -q
```

The script caches DPR's Natural Questions train and dev QA tables in `data/nq/raw/` and writes `data/nq/pilot.json` with 200 train and 100 dev questions by default. The file records seed 42, counts and checksums of the input tables. Repeated questions within a split are grouped and their answer aliases are preserved. If a normalized question appears in both official splits, it is removed from the training pool before sampling. The test split is reserved for final evaluation.

You can pass `--train-size`, `--dev-size`, `--seed`, and `--data-dir`. To use previously downloaded inputs, place `nq-train.qa.csv` and `nq-dev.qa.csv` in the selected data directory's `raw/` subfolder.

[DPR data sources and NQ license references](https://github.com/facebookresearch/DPR/blob/main/dpr/data/download_data.py) · [Natural Questions dataset](https://github.com/google-research-datasets/natural-questions)

## Shared passage corpus

After preparing the questions, run:

```powershell
.\.venv\Scripts\python.exe -B prepare_nq_corpus.py
.\.venv\Scripts\python.exe -B run_rag_cli.py --corpus data/nq/passages.json --top-k 5 "Who was the first person to walk on the Moon?"
```

The corpus script downloads DPR's NQ training gold-context archive (about 44 MB) and writes up to 10,000 Wikipedia passages and a source/checksum manifest to `data/nq/`. It splits contexts into 100-word passages and deduplicates title/text pairs. It prioritizes contexts linked to the pilot training questions and fills the rest of the pool from other NQ training contexts using the pilot seed. Other questions' training contexts supply distractors. Both train and dev questions search this same pool.

The frozen CLI defaults to the paper's pretrained BART-large generator. Use `--generator-model facebook/bart-base` to rerun the earlier prototype. The JSON-corpus CLI encodes passages in batches each time it starts.

## December 2018 Wikipedia index

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B prepare_wiki_index.py
.\.venv\Scripts\python.exe -B run_rag_cli.py --index-dir data/wiki/nq-100k --top-k 50 "Who was the first person to walk on the Moon?"
```

The builder samples 100,000 original 100-word passages from Wiki-DPR multiset shards 23, 76 and 129 with seed 42, drawing about one-third of the sample from each shard. Selection uses no Natural Questions examples or labels. Three shards cover only part of Wikipedia, so answer coverage depends on the sampled text. The CPU FAISS HNSW index uses the published multiset vectors and maximum inner product. The CLI pairs these vectors with the public multiset DPR question encoder. The public checkpoint includes WebQuestions and CuratedTREC as well as Natural Questions and TriviaQA. The exact initialization used by the original RAG paper has not been verified.

The saved directory contains passage IDs and text, the FAISS binary, and a manifest with source revisions and file checksums. Use `--count`, `--seed`, `--shards`, and a new `--output-dir` for another sample.

[Wiki-DPR release](https://huggingface.co/datasets/facebook/wiki_dpr) · [DPR multiset question encoder](https://huggingface.co/facebook/dpr-question_encoder-multiset-base)

## Frozen Natural Questions baseline

```powershell
.\.venv\Scripts\python.exe -B evaluate_nq.py
```

The evaluator uses the dev questions in `data/nq/pilot.json`, the saved Wikipedia index, and frozen BART-large. It retrieves 50 passages and applies greedy candidate generation with Thorough Decoding. `data/nq/frozen-baseline.json` records the configuration, predictions, accepted answers, passage IDs, and metrics. Re-running the command resumes an interrupted evaluation after checking the input and model configuration.

Corpus coverage and Hit@50 use [DPR-style answer matching](https://github.com/facebookresearch/DPR/blob/main/dpr/data/qa_validation.py) on passage text. A hit is an uncased contiguous token match against any accepted answer. Such a match can be incidental. Exact Match follows the [reference RAG evaluation](https://github.com/huggingface/transformers-research-projects/blob/main/rag/utils_rag.py) and ignores case, ASCII punctuation, articles, and extra whitespace.

## Jointly trained pilot

```powershell
.\.venv\Scripts\python.exe -B train_nq_pilot.py
.\.venv\Scripts\python.exe -B evaluate_nq.py --checkpoint data/nq/joint-pilot/weights.pt --output data/nq/joint-pilot-dev.json
```

The pilot trains BART-large and the DPR question encoder jointly for two epochs over the training split, with a separate example for each accepted answer. The passage vectors and FAISS index stay fixed. Held-out evaluation uses the same index, 100 dev questions and top-50 Thorough Decoding as the frozen baseline. The evaluator checks the checkpoint's training IDs against the dev split and records the checkpoint hash.

### Reference input format

The frozen CLI and new joint-training runs default to the released RAG context layout, with the Wikipedia title and passage before the question and a fixed 300-token input limit. Previously saved joint checkpoints use the earlier question-first layout. The evaluator selects that layout when loading those checkpoints. Pass `--context-format pilot` to reproduce the existing frozen baseline.

[Released RAG input builder](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/rag/retrieval_rag.py) · [Released Natural Questions configuration](https://huggingface.co/facebook/rag-sequence-nq/blob/main/config.json)
