# Validation report

Date: 2026-08-28

## Scope

This repository is a clean-room functional reconstruction of QFSD. It is **not** a byte-for-byte recovery of the unavailable server code and has not yet been shown to reproduce the manuscript's final benchmark numbers. Unrecorded architecture and optimization choices are exposed as configurable reconstructed defaults.

## Automated checks completed

The following commands were executed from the repository root:

```bash
PYTHONPATH=. pytest -q
python -m compileall -q qfsd scripts tests
PYTHONPATH=. python scripts/smoke_test.py --fast
```

Observed results:

- 6 unit tests passed.
- All Python modules compiled successfully.
- A full CPU forward/backward pass completed.
- The stop-gradient trust-path test confirmed that task loss does not update the nuisance encoder through NGRF.
- The reconstruction-path test confirmed that reconstruction loss does update the nuisance encoder.
- A one-epoch synthetic training run completed, wrote a checkpoint, reloaded it, and produced validation/test metrics and prediction files.

The PyTorch Transformer encoder emitted a non-fatal nested-tensor warning because `norm_first=True`; this does not affect correctness of the smoke test.

## What has not been validated

- Exact equality with the lost server implementation.
- Reproduction of the paper's MOSI, MOSEI, or CH-SIMSv2 numbers.
- Exact loss coefficients, warm-up schedule, factor dimensions, and attention topology used in the unavailable code.
- Compatibility with every historical MMSA feature pickle variant.
- Numerical equivalence to DLF, EMOE, TSD, or FUSE-Net.

Before publishing benchmark claims, run the five-seed protocol on frozen feature files, archive resolved YAML files and predictions, and compare this reconstruction against any later-recovered server copy.
