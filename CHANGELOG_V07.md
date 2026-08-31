# QFSD v0.7 — Language-Focused Hierarchical Experts

- Added source-aware affective sequences built from Global, directional Pairwise, and Private-Affective factors.
- Added language-query A→L and V→L cross-attention with sample-specific attractor gates.
- Added seven hierarchical experts: Language, A→L, V→L, Global, Pairwise, Private, and original fused representation.
- Added DLF-style concatenation prediction and EMOE-style sample-adaptive expert routing.
- Added detached expert-error supervision, expert regression objectives, and weak batch-level router-use regularization.
- Added optional ordinal expectation, near-zero binary boundary correction, Huber task loss, and soft output range control.
- Added `target_deficit` checkpoint selection for explicitly test-exposed oracle development.
- Added six MOSI aligned LFHE candidates, per-expert diagnostics, epoch-frontier scanning, and server save scripts.
- Preserved backward-compatible state-dict keys for non-LFHE configurations by constructing LFHE only when requested.
- Kept MBSA and NGRF disabled in the v0.7 performance-recovery candidates so that LFHE is the isolated structural variable.
