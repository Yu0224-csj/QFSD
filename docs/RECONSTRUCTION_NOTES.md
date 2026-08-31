# Reconstruction notes

## What is source-supported

The current manuscript supports the following high-level design:

1. Four semantic factor types: Global Shared, Pairwise Shared, Private Affective, and Nuisance Residual.
2. Pair-specific source views with a pair-shared coordinate system.
3. Global and pair pooled matching, private redundancy reduction, auxiliary affective supervision, nuisance label-independence, factor separation, and reconstruction.
4. MBSA before structured affective interaction.
5. SAI only among the nine affective units.
6. Stop-gradient nuisance summaries used to calibrate final affective weights.
7. Raw nuisance sequences excluded from the sentiment-content path.

## Inferred implementation choices

The lost server code is unavailable, and the manuscript does not preserve every implementation detail. The following defaults are therefore reconstructed rather than recovered:

- `hidden_dim=128`, `num_heads=4`, one unimodal Transformer layer, and one SAI layer;
- token-wise two-layer MLP factor encoders;
- mask-aware adaptive pooling of long unaligned sequences;
- `L1` main regression loss;
- linear normalized HSIC;
- the default loss coefficients in `configs/base.yaml`;
- five warm-up epochs;
- geometric pair trust;
- AdamW and separate BERT learning rate.

Before reporting final paper numbers, retune these values on the validation set and archive the resolved configuration for every seed.

## Differences from supplied public repositories

- **DLF:** this reconstruction adopts the common MMSA data convention and the general use of BERT/temporal encoders, but does not copy DLF model source. QFSD does not use the DLF language-focused attractor.
- **EMOE:** QFSD inherits the idea of sample-dependent weighting and unimodal predictive preservation at a conceptual level. It does not copy EMOE source, and its trust signal is nuisance-conditioned rather than prediction-error-derived.
- **TSD:** QFSD reimplements pairwise shared factors and structured factor contexts from the paper description. No official TSD code was found.
- **FUSE-Net:** QFSD reimplements an explicit nuisance factor and reconstruction, but raw nuisance is prohibited from direct affective fusion. No official FUSE-Net code was found.

## Reproducibility warning

This repository should be presented publicly as a reconstructed implementation until it is compared against the recovered server version or validated against frozen experiment artifacts.
