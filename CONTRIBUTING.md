# Contributing

1. Open an issue describing the intended change.
2. Add or update tests for model-shape, gradient-flow, or data-schema changes.
3. Run `pytest -q` and `python scripts/smoke_test.py`.
4. Do not commit datasets, pretrained weights, private paths, or unreleased benchmark predictions.
5. Clearly label any reconstructed or inferred hyperparameter.
