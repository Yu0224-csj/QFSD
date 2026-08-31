# Paper-to-code map

| Manuscript concept | Code |
|---|---|
| Modality encoders and common projection | `qfsd/models/encoders.py` |
| Global, pairwise, private, nuisance encoders | `qfsd/models/factorization.py` |
| Pair source projections and pair-shared core | `QuadFactorizer.pair_source_projections`, `pair_cores` |
| Source-ID embeddings | `QuadFactorizer.source_embeddings` |
| Global consistency | `QFSDObjective` → `com` |
| Pairwise matching | `QFSDObjective` → `pair` |
| Private HSIC | `QFSDObjective` → `pri` |
| Affective auxiliary heads | `QFSDModel.auxiliary_heads`, `QFSDObjective` → `aff` |
| Nuisance label-independence | `QFSDObjective` → `nui` |
| Cross-factor covariance separation | `qfsd/losses/structural.py` |
| Factor-sufficient reconstruction | `QuadFactorizer.decoders`, `masked_reconstruction_loss` |
| MBSA | `qfsd/models/mbsa.py` |
| SAI | `qfsd/models/sai.py` |
| NGRF | `qfsd/models/ngrf.py` |
| Source-balanced pair pooling | `QFSDModel._pool_refined` |
| Full objective | `qfsd/losses/objective.py` |
| Warm-up before calibration | `qfsd/training/engine.py` |
