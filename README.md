# P13 � Retrieval-Augmented Generation

## Full Natural Questions run

With the existing 100,000-passage Wiki-DPR index and the Falcon environment, start or resume from the repository root.

```powershell
.\.venv\Scripts\python.exe -B -m experiments.full_queue
```

The queue consumes all rows of the DPR Open-NQ train release and expands every annotated answer separately. The release has 79,168 training rows, 8,757 dev and 3,610 test. These are each one below Table 7 of Lewis et al. The dev file is fingerprinted and reserved. The score and all paired retrieval evaluations use the complete official test file. Appendix A specifies greedy Thorough Decoding with 50 passages. The top-one variant changes the count to one. BM25 and random change passage selection only. The reader-length variant takes the first 50 words and the untitled variant removes the title from BART input.

The run starts from pretrained BART-large and the multiset DPR query encoder matching the cached index. Adam jointly minimizes negative marginal log likelihood over the top five documents. The two epochs, effective batch of 32, microbatch of two, seed 42, BF16 and learning rates 3e-5 and 1e-5 are local settings. The experiment uses the public DPR release. Exact identity with the authors' internal files, hyperparameters and initial weights is unverified.

Back up data/p13/nq-full, data/nq/raw and data/wiki/nq-100k. The fit directory contains resume.pt with optimizer and RNG, config.json, curve.json and, once complete, weights.pt. Each periodic save occurs after 128 updates or at the epoch boundary. Progress resumes from the last complete save. Each evaluation file saves every 25 questions and at completion. The queue writes run.log, status.json and verified results.json and sounds a Windows notification on exit. A process killed by a power loss can leave a stale status. Relaunch the same command after a restart.

## Earlier P13 pilot experiments

Run the pilot experiment queue with the project environment:

```powershell
.\.venv\Scripts\python.exe -B -m experiments.queue
```

Install requirements.txt in a CUDA-enabled PyTorch environment. The first run downloads missing inputs. Restore the archived data directory to reproduce an existing run using the exact index. The queue saves logs and completion/failure markers under data/p13/queue. It emits a Windows notification sound and writes notification.json on exit. Reissue the same command after an outage. A saved training update includes model parameters, AdamW moments, offset, RNG and mixed-precision scaler. Keep each experiment checkout and its data together. On Colab use P13.ipynb from a Drive-backed checkout.

| Entry point | Purpose |
|---|---|
| experiments/data.py | Prepare SQuAD v1.1 and its shared passage index |
| experiments/benchmark.py | Compare learning rates, effective batch sizes and loader workers |
| experiments/train.py | Joint BART-large and DPR question-encoder training, training-only validation and checkpoint recovery |
| experiments/evaluate.py | Score the same 100 questions per dataset across five one-factor changes |
| experiments/aggregate.py | Recompute paired results and error groups from prediction files |
| experiments/inspect_model.py | Save parameter counts, gradient norms, shapes, activation image and loss curves |
| experiments/demo.py | Run a local Gradio demo with retrieved passages, document probabilities and candidate scores |

Launch the demo with `python -m experiments.demo squad` or select nq. Inspect data/p13/results.csv for paired changes against each top-five baseline. The most-frequent training answer provides a simple QA comparison. BM25 and random select documents while retaining DPR weights for marginalization. The length and title experiments change the text read by BART at inference. Their document index is fixed. Token containment can match unrelated passages.

Back up the complete data/p13 directory, data/wiki/nq-100k, data/nq, data/squad and the Git checkout including this branch. The Hugging Face cache can be downloaded again at the revisions listed in SOURCES.md. Keep GPU checkpoints, optimizer states, indexes and datasets outside Git. Codex assisted with implementation and experiments. Team contributions require each student's own work and commits.

## Recorded Falcon experiments

**NQ**. Top-five DPR scored 0.0% EM and retrieved an answer string for 9.0% of questions. An accepted answer appeared in its candidate list for 1 of 100 questions.

**SQUAD**. Top-five DPR scored 15.0% EM and retrieved an answer string for 90.0% of questions. An accepted answer appeared in its candidate list for 40 of 100 questions.

On SQuAD, top-one DPR improved EM while reducing annotated-paragraph recall. The five-passage decoder proposed correct answers on more questions but frequently selected a different candidate. For the Edward John Noble question, top one returned Life Savers and top five selected Endo. BM25 selected the annotated paragraph more often than top-five DPR. Truncating generator input or removing titles improved EM on this split. Random retrieval lost most of the accuracy.

On NQ, BM25 produced one correct answer (Japan). The other RAG conditions scored zero. The annotated full-scale RAG-Sequence result in Lewis et al., Table 1, is 44.5% on the NQ test split. Here the model trained on 184 questions and searched a reduced index on a different split. These results do not establish a reproduction of the published accuracy. One correct candidate was present under the dense top-five baseline and did not win.

The index capacity comparison used training queries only. Keeping the original NQ pilot preserved comparability. SQuAD used a larger budget of 512 training paragraphs and 100 dev paragraphs. Budgets were chosen as pilot ceilings and checked against the benchmark; they are not measured hardware maxima.

See [paired results](evidence/results.csv), [artifact fingerprints](evidence/verification.json) and [loss curves](evidence/curves.png). Prediction files, logs, optimizer checkpoints and the locally executed notebook are in data/p13.

## Earlier pilot workflows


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
