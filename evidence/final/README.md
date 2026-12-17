# Final RAG-Sequence experiments

Each row below identifies a separate experiment. Run the modules from the repository root with `python -B -u -m experiments.<module>`. They require local data and checkpoints. The summaries here contain no model weights or question text.

| Results | Module | What was held fixed |
|---|---|---|
| [NQ reproduction](nq-3610.csv) | `full_queue` | All 3,610 Open-NQ test questions, 100K Wiki-DPR passages, jointly trained epoch 3 BART and DPR |
| [DPR across epochs](dpr-epochs.csv) | `dpr_comparison` | The same 3,610 questions and index, with FAISS and exhaustive search |
| [Three DPR encoders](dpr-comparison.csv) | `compare_rag_dpr` | Same retrieval setup, including the released RAG-Sequence-NQ question encoder |
| [NQ retriever replacement](nq-250.csv) | `pretrained_ablations` | Seed 42 sample of 250 NQ test questions, epoch 3 BART and pretrained Multiset DPR |
| [SQuAD transfer](squad-250.csv) | `squad_transfer` | 250 SQuAD v1.1 development questions, frozen Multiset DPR and a shared index of sampled SQuAD paragraphs |

The NQ reproduction table converts the last seven completed counts in `data/p13/nq-reference/run.log` to EM percentages. The other tables are copies of the runners' aggregate CSVs. The 250-question NQ study is exploratory because test retrieval scores informed the retriever choice. Its EM cannot be compared directly with the full test score to isolate the effect of the swap.

SQuAD starts from the NQ generator and fine-tunes BART on 2,000 questions for two epochs. A separate 250-question validation split selected epoch 2. The before and after rows use the same evaluation questions. The five ablations compare against the after row.

For both 250-question studies, the baseline retrieves 50 passages. The variants change the count to one, select with BM25, shorten text to 50 words, remove titles, or sample random passages. BM25 and random selection retain DPR weighting. Passage hits measure answer-string containment. SQuAD paragraph recall measures retrieval of the annotated source paragraph.
