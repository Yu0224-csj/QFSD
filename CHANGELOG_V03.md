# QFSD v0.3 candidate changelog

- Replaced feature-scaling MBSA with additive attention-logit admission priors.
- Added SAI parameter sharing (`none`, `type`, `all`) and optional factor-ID embeddings.
- Added relative-softmax nuisance trust and detached error-supervised trust loss.
- Added ordinal, binary, group-level, modality-level, language-anchor, and factor-type auxiliary heads.
- Added optional language-residual prediction and ordinal-regression blending.
- Added global/pairwise symmetric InfoNCE objectives.
- Added weak factor-type/modality usage regularization for final fusion.
- Added optional train-time modality corruption for reliability learning.
- Added validation-only model screening and composite checkpoint selection.
- Added reproducible one-seed screening, three-seed confirmation, five-seed final, TSD comparison, and snapshot scripts.
- Changed package version to 0.3.0.
