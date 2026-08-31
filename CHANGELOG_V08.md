# QFSD v0.8 — Complementary Residual Experts

## Motivation

The v0.7 LFHE diagnosis showed that all complete-label experts were almost
perfectly correlated, the learned router entropy was nearly maximal, and its
top-1 action matched the per-sample best branch less often than a random
seven-way selector.  At the same time, the label-dependent per-sample oracle
was much stronger than every fixed combination.  v0.8 therefore changes the
functional contract of the experts rather than adding another dense router.

## Added

- `ComplementaryResidualExperts` (CRE).
- Language as the complete-label baseline/null action.
- Six bounded complementary residual candidates: A→L, V→L, Global, Pair,
  Private, and original QFSD Fused.
- Branch-local utility scorers and sparse top-k routing.
- Detached error-based soft router targets plus best-action cross entropy.
- Utility supervision for A→L and V→L attractor gates.
- Optional weak residual-decorrelation diagnostic.
- Six exposed-test MOSI aligned candidates and new reporting utilities.

## Compatibility

- v0.7 `hierarchical_experts` remains available and unchanged.
- Existing plain and language-residual QFSD configurations remain valid.
- Prediction exports retain the v0.7 `expert_prediction_*` and
  `expert_weights` keys so existing analysis scripts can be adapted easily.

## Protocol note

The provided `oracle_exposed_v08` configurations intentionally use the
official test split for epoch selection.  They are reconstruction/upper-bound
development artifacts and must not be reported as untouched-test results.
