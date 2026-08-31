# QFSD v0.9 Validation Record

Build basis: uploaded server snapshot `QFSD_v08_server_after_results_20260829-215502.tar.gz`.

Source snapshot SHA-256:

```text
fd338a692a1bcd59474521824dc8cfec721f23c7413fd0d36ee2150430477406
```

Validation completed locally:

- archive extraction: passed;
- Python compileall for `qfsd`, `scripts`, and `tests`: passed;
- complete unit-test suite: **31 passed**;
- frozen-decision feature assembly: passed;
- near-identity initialization: passed;
- fixed exposed-stack formula: passed;
- bounded dual-decision forward/backward: passed;
- synthetic QFSD-v0.7 checkpoint → frozen train/valid/test cache export: passed;
- synthetic cache end-to-end train/evaluate/checkpoint/prediction export: passed;
- standalone `scripts/smoke_test_frozen_decision.py`: passed;
- seven v0.9 configuration files: parsed successfully;
- packaged patch application on a clean v0.8 snapshot: passed.

These checks validate software behavior only. No real MOSI performance is claimed until the server-side v0.9 sweep completes. The source backbone and v0.9 decision head are both used under an explicitly test-exposed oracle protocol.
