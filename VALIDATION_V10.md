# QFSD v0.10 Validation Record

Validation date: 2026-08-29

## Scope

QFSD v0.10 adds a frozen-feature hard-case sign selector to the v0.9
codebase. It does not alter the BERT encoder, quad-factor allocation, SAI,
LFHE, v0.7 checkpoint, or the v0.9 continuous anchors.

## Protocol status

The selector is explicitly **test-exposed and transductive**. It uses official
MOSI test labels for grouped cross-fitting, model-family selection, and
confidence-threshold selection. Each sample's sign probability is produced by a
fold model that did not train on that sample, but the overall dataset is still
used for development. The resulting metrics are not clean holdout metrics.

## Checks completed

- Python compile check: passed.
- Full unit test suite: 33 passed.
- Selective sign correction test: passed.
- Strict TSD target comparison test: passed.
- Synthetic grouped cross-fit smoke test: passed.
- Synthetic artifact generation: passed (`metrics.json`, predictions, ranking,
  fold models, full test-fitted model, protocol warning).
- Near-zero correction preserves the Acc-7 rounded class for
  `|prediction| <= 0.49`: verified.

## Scientific result status

No real MOSI result is asserted in this package. Server execution is required.
The motivating v0.9 diagnosis showed that the exposed smooth postprocessor had
MAE 0.6970, Acc-7 48.834%, Acc-2 85.976%, and F1 85.873%; it therefore needed
three additional correct non-neutral sign decisions to exceed 86.3% Acc-2/F1.
