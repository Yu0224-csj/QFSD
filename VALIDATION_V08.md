# QFSD v0.8 validation record

Local package validation completed before packaging:

- Python compileall: passed.
- Full test suite with bounded thread counts: 26 passed.
- CRE forward shapes and candidate export: passed.
- Sparse top-k weights sum to one and obey enabled-expert masks: passed.
- Residual, utility-router, attractor-utility and optional diversity losses:
  finite and backward-capable.
- Audio perturbation changes the A→L candidate: passed.
- Synthetic one-epoch train/validation/test/checkpoint/prediction export: passed.
- `report_cre.py` diagnostics on exported synthetic predictions: passed.
- Six MOSI v0.8 oracle configurations resolve successfully.

Scientific MOSI performance is not validated locally and must be obtained on
the server.  Oracle configurations are explicitly test-exposed.
