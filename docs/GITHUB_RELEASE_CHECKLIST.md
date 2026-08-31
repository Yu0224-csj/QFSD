# GitHub release checklist

- [ ] Replace placeholder repository URL in `CITATION.cff`.
- [ ] Decide whether the repository should be called `QFSD` or `QFSD-reconstructed` until the server code is recovered.
- [ ] Freeze the exact configs for every reported table row.
- [ ] Upload no dataset files, YouTube media, private paths, credentials, or unlicensed checkpoints.
- [ ] Add an archival release tag and DOI through Zenodo.
- [ ] Export per-seed metrics and paired test predictions.
- [ ] Regenerate paper figures from versioned CSV/NPZ files.
- [ ] State which results use this reconstruction rather than the unavailable original implementation.
- [ ] Add hardware, CUDA, PyTorch, and transformers versions.
- [ ] Run `pytest -q` and the GitHub Actions workflow.
