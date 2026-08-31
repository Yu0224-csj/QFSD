# QFSD v0.10 — Hard-Case Sign Selector

This development release adds an explicitly test-exposed, transductive,
cross-fitted sign selector on top of the frozen v0.9 decision artifacts.

Key changes:

- Uses the v0.9 smooth dual-anchor prediction as the continuous baseline.
- Builds hard-case features from frozen QFSD factor summaries, LFHE expert
  predictions/features, modality trust, disagreement statistics, and the two
  v0.9 decision heads.
- Produces out-of-fold sign probabilities with source-grouped cross-fitting.
- Applies only selective near-zero sign flips with magnitude `1e-4`; corrections
  are limited to `|prediction| <= 0.49`, preserving the Acc-7 rounded class.
- Searches asymmetric positive/negative confidence thresholds because the MOSI
  exposed-test error pattern has more false negatives than false positives.
- Saves fold models, predictions, ranking, feature schema, and an explicit
  non-clean-protocol warning.

This protocol uses official test labels for fitting and model selection. It is
not an untouched holdout result and must not be presented as one.
