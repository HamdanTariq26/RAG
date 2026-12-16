# P13 implementation checklist

- [x] Preserve the existing repository under its configured author and create an experiment branch.
- [x] Read P13 and common coding requirements in the supplied guide. GUIDE.md and NOTES.md were absent from both project checkouts.
- [ ] Inventory hardware and disk, benchmark AMP, batches, loader workers and caching before selecting sizes.
- [ ] Record trusted data and model sources, pinned revisions, hashes, licences and the installed environment.
- [ ] Validate real-data splits, training-only statistics, Dataset/DataLoader, labelled batch visualization, layer shapes, hand parameter count and gradients.
- [ ] Overfit one real batch, interpret initial sequence loss, sweep learning rates and save training/validation curves.
- [ ] Verify atomic checkpoint recovery including optimizer, epoch, step, RNG and scaler.
- [ ] Reproduce reduced Natural Questions RAG-Sequence and fine-tune on an independent dataset with a simple baseline.
- [ ] On each dataset run five paired changes to a fixed baseline: k, BM25, passage length, title removal and random retrieval.
- [ ] Log configs, input fingerprints, predictions, timings, errors, and metrics; aggregate paired results and analyze errors on both splits.
- [ ] Provide one resumable queue command with failure logging and completion notification.
- [ ] Finish Colab notebook, Gradio demo with retrieval internals, architecture evidence, dependency pins, README, backup instructions and AI-use disclosure.
- [ ] Verify tests, entry points, Git exclusions and final requirement evidence. Other team members must make their own contributions.
