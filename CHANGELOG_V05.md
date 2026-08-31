# QFSD v0.5

- Added grouped train+valid cross-validation for MOSI/MOSEI.
- Added source-video leakage guards.
- Added deterministic Top-K checkpoint parameter averaging.
- Added OOF-only affine calibration with a minimum-gain selection rule.
- Added test-once CV ensemble evaluation and complete fold manifests.
- Added split-distribution audit utility.
- Added MOSI/MOSEI Paratera launch scripts.

- Deferred test loading until all folds and OOF calibration are frozen; development split audit now excludes test by default.
