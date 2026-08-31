# QFSD v0.4 TSD Anchor validation

Validated in the artifact environment:

```text
python -m compileall -q qfsd scripts: passed
pytest -q: 12 passed
python scripts/smoke_test_tsd_anchor.py: passed
```

The smoke metrics are generated from synthetic random data and are not scientific results.

The TSD Anchor is isolated from the existing QFSD model. Existing QFSD tests continue to pass. New tests verify:

- 9 TSD subspaces and no nuisance branch;
- pairwise encoder sharing within each modality pair;
- factor-weight normalization;
- finite TSD structural losses;
- backward gradients through factorization, SACA, and supervisor.
