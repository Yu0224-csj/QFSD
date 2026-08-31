# QFSD v0.6 — Explicit Exposed-Test Oracle Protocol

This version adds an intentionally labeled legacy/oracle development mode.
It is designed to audit how much performance can be obtained when the official
test split is evaluated during training, as occurs in some public MSA training
code. It is **not** a clean holdout protocol.

## Added

- `training.protocol_mode`: `clean`, `legacy_monitor`, or `test_oracle`.
- Per-epoch test metrics in `history.csv` for exposed modes.
- Test-driven checkpoint/scheduler/early-stopping support in `test_oracle`.
- Mandatory exposure notice and protocol metadata in every run.
- `scripts/run_exposed_oracle_sweep.py` with target-based ranking.
- MOSI aligned stage-1 oracle sweep and custom multi-seed expansion scripts.
- Aligned/unaligned MOSI and MOSEI exposed-oracle configuration templates.

## Research-use boundary

Oracle outputs are internal diagnostics. They must not be described as results
from an untouched test set. The warning file is intentionally retained beside
all run artifacts.
