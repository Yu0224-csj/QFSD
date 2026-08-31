# QFSD v0.9 — Frozen-Backbone Dual-Decision Correction

- Adds a cached feature export path for a retained QFSD-v0.7 LFHE checkpoint.
- Freezes BERT, modality encoders, quad-factor allocation, SAI, LFHE attention,
  expert heads, and the original v0.7 predictor.
- Trains only a small bounded decision head with regression, ordinal, and sign
  corrections.
- Supports a learned capped expert blend and two explicitly recorded
  exposed-test stack anchors from the v0.7 diagnostic.
- Adds safety loss, correction-energy regularization, ordinal/sign-head
  objectives, final-prediction Acc-7 interval and sign-margin objectives,
  train-split sign balancing, utility-supervised correction gates, and optional
  frozen-predictor utility supervision.
- Adds deterministic cache export, six MOSI aligned oracle candidates, ranking,
  reporting, server scripts, and regression tests.
- Keeps exposed-test artifacts explicitly marked as unsuitable for clean holdout
  comparison.
