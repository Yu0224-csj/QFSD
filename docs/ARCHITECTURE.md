# Architecture

## 1. Inputs

For modality `m ∈ {L,A,V}` the model receives a sequence `X_m ∈ R^{B×T_m×d_m}` and a validity mask. Text can instead be an MMSA BERT triple `[input_ids, attention_mask, token_type_ids]`.

Each modality is encoded and projected to a common hidden width `d`:

```text
H_L, H_A, H_V : [B, T_m, d]
```

Long unaligned sequences may be mask-aware adaptively pooled to the configurable `max_tokens` length. This is a reconstruction choice made for tractable structured attention.

## 2. Quad-factor allocation

Every source modality produces five tensors belonging to four semantic types:

```text
C_m                                  Global Shared
S_mn^(m), S_mk^(m)                   two Pairwise Shared views
P_m                                  Private Affective
N_m                                  Nuisance Residual
```

The global encoder is shared by all modalities. Each pair has source-specific projections and a shared pair core. Private and nuisance encoders are source-specific.

The two directional pair views are concatenated after adding source-ID embeddings. The final pair summary is source-balanced: the two directional segments are pooled separately and averaged.

## 3. Structural objectives

The loss module implements:

- global pooled consistency;
- pair-view matching;
- weak HSIC redundancy reduction among private factors;
- auxiliary sentiment regression for all nine affective factors;
- HSIC label-independence for nuisance summaries;
- within-source cross-covariance separation across the five source-aligned factors;
- full reconstruction of the encoded modality;
- batch-level MBSA balancing.

These objectives are inductive biases, not a proof of latent identifiability.

## 4. MBSA

MBSA scores pooled global summaries and computes sample-specific admission weights. A KL term discourages persistent dataset-level monopolization, while an entropy floor prevents extreme collapse. During SAI, the weights scale only global key/value context; the unscaled global sequence remains the query and residual path.

## 5. SAI

SAI first self-refines each affective factor and then applies sparse cross-factor attention:

```text
S_mn <- {S_mn, C_m, C_n, P_m, P_n}
C_m  <- {C_m, pair factors incident to m, P_m}
P_m  <- {P_m, C_m, pair factors incident to m}
```

Nuisance sequences never appear as query, key, or value.

## 6. NGRF

A stop-gradient pooled nuisance summary produces one scalar trust value per modality. Global and private units inherit their source trust. Pair trust is configurable (`geometric`, `minimum`, `product`, `harmonic`, or learned).

Content logits and trust are combined in log space:

```text
e_k = u_k + eta * log(q_k + eps)
psi = softmax(e)
F = sum_k psi_k W_k z_k
```

Because `psi` is normalized, trust is relative within a sample, not an absolute probability that a modality is clean.
