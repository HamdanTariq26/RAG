# Reproduction notes

| Observed symptom | Diagnosis | Change and evidence |
|---|---|---|
| PowerShell reported a missing interpreter or missing pytest. | The active AI environment and the project environment resolved to different Python executables. | The queue launches each child with sys.executable. Run pytest using the same interpreter as the queue. |
| The original frozen reader echoed the question and passages. | The pilot placed the question first, whereas the released RAG configuration places the title and passage before the question. Frozen denoising BART also has no downstream QA training. | Implemented both layouts explicitly and reran the reference baseline. tests/test_generation.py checks the exact reference input and token limit. Reordering alone did not resolve zero EM. |
| A stopped frozen evaluation could not resume. | The saved JSON contained null bytes. The cause of the file corruption was not established. | Preserved the damaged file and reran under a new name. The experiment trainer writes a temporary checkpoint before replacing the last successful save. Both new trainers exercise a controlled stop and subsequent process restart. Back up the checkpoint directory for protection against disk loss. |
| The original small joint model repeated a few answers. | Most training questions lacked an answer string in the initially retrieved contexts. Supervision often supplied an answer without supporting text. | An additional reader trained on real annotated contexts produced fewer repetitions. Data quantity, evidence and optimization changed together, so this does not isolate one cause. See the historical data/nq/joint-grounded results. |

## Interpreting experiments

The new ablations measure inference sensitivity after training. The query encoder selects documents via a non-differentiable index lookup, then the trainer reconstructs those fixed vectors and recomputes inner products in PyTorch. The gradient reaches the question encoder through document weights. A title removal or passage-text truncation changes the generator input only. Using BM25 changes which documents enter the candidate set. The generator and document-weight scoring rule are shared across these conditions. The random condition is seeded by question ID.

Report the held-out dev split, number of training questions, passage count and initialization with every comparison. A passage containing a number or common name can match a reference string by coincidence. Errors with a string hit warrant reading the passage before attributing the failure to generation. The SQuAD sample includes the dev paragraphs in the searchable corpus; dev questions and answer labels do not update model weights. Its hit rate is not comparable to arbitrary Wikipedia subsampling on NQ.
