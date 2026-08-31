# QFSD v0.7 LFHE validation

Local validation was performed on the packaged source tree with CPU PyTorch.

- `python -m compileall`: passed.
- `pytest`: 22 passed.
- Synthetic one-epoch train/validation/test smoke run: passed.
- Hierarchical expert weights sum to one.
- A->L and V->L gates have valid batch-wise scalar shapes.
- Expert, router, and router-balance losses are finite and backpropagate.
- The A->L expert changes when the acoustic input is perturbed.
- Existing nuisance-gradient role tests remain passing.

Scientific MOSI/MOSEI results are not claimed by this validation file. They must be produced on the server datasets.
