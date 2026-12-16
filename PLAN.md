# P13 implementation checklist

- [x] Preserve the existing repository under its configured author and create an experiment branch.
- [x] Read P13 and common coding requirements in the supplied guide. GUIDE.md and NOTES.md were absent from both project checkouts.
- [x] Inventory hardware and disk, benchmark AMP, batches, loader workers and caching against the pilot size ceilings. See evidence/capacity.json and evidence/benchmark.json.
- [x] Record trusted data and model sources, pinned revisions, hashes, licences and the installed environment.
- [x] Validate real-data splits, training-only statistics, Dataset/DataLoader, labelled batch visualization, layer shapes, hand parameter count and gradients.
- [x] Overfit one real batch, interpret initial sequence loss, sweep learning rates and save training/validation curves.
- [x] Verify atomic checkpoint recovery including optimizer, epoch, step, RNG and scaler.
- [x] Reproduce reduced Natural Questions RAG-Sequence and fine-tune on an independent dataset with a simple baseline.
- [x] On each dataset run five paired changes to a fixed baseline: k, BM25, passage length, title removal and random retrieval.
- [x] Log configs, input fingerprints, predictions, timings, errors, and metrics; aggregate paired results and analyze errors on both splits.
- [x] Provide one resumable queue command with failure logging and completion notification.
- [x] Finish Colab notebook, Gradio demo with retrieval internals, architecture evidence, dependency pins, README, backup instructions and AI-use disclosure.
- [x] Verify tests, entry points, Git exclusions and final requirement evidence. Other team members must make their own contributions.

## External checks

- [ ] Execute on an actual hosted Colab T4. The checked-in notebook ran locally top to bottom on Falcon.
- [ ] Other students author their own commits and demonstrate contributions. Only Hamdan's identity was used here.
- [ ] Publish the experiment branch to GitHub. The completed branch and evidence are local.
- [ ] Match the published NQ accuracy. This reduced experiment measured the gap; its baseline did not match the paper.
