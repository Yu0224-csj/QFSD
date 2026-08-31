# QFSD v0.5 Validation

Validated on the packaged source tree:

- `python -m compileall -q qfsd scripts tests`: passed.
- `PYTHONPATH=. pytest -q`: 15 passed.
- The patch was applied to a fresh extraction of the uploaded v0.4 server snapshot; version 0.5.0 and all tests passed.
- A synthetic MMSA-style pickle completed a full 2-fold grouped CV run:
  - only train+valid were opened during fold training and OOF calibration;
  - `PRE_TEST_FREEZE.json` was written before the test dataset was instantiated;
  - Top-K checkpoint averaging, OOF collection, affine-calibration decision, test ensemble evaluation, and checkpoint pruning completed;
  - `metrics.json`, `fold_manifest.json`, OOF and test prediction archives were generated.

Synthetic metrics are connectivity checks only and are not scientific results.
