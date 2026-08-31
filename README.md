# QFSD: Role-Constrained Quad-Factor Disentanglement

This repository is a **clean-room functional reconstruction** of the QFSD codebase from the manuscript, the supplied DLF and EMOE repositories, and the published descriptions of TSD and FUSE-Net.

> **Important:** this is not a byte-for-byte recovery of the unavailable server code. It is an independently written implementation that follows the current paper equations and preserves the intended information-flow constraints. Hyperparameters that were not recorded in the manuscript are marked as reconstructed defaults and should be retuned before reporting final numbers.

## Core design

QFSD jointly learns four semantic factor types:

- **Global Shared**: affective evidence intended to be common across all modalities.
- **Pairwise Shared**: source-conditioned views with a pair-shared core for `LA`, `LV`, and `AV`.
- **Private Affective**: modality-local affective evidence.
- **Nuisance Residual**: label-independent residual information used for reconstruction and scalar trust calibration.

The prediction path obeys a strict rule:

```text
Global / Pairwise / Private -> Structured Affective Interaction -> calibrated fusion -> sentiment
Nuisance -> reconstruction + stop-gradient trust head
Raw nuisance tokens do not enter affective attention or the final content vector.
```

## What is included

- PyTorch implementation of QFSD, MBSA, SAI, NGRF, all structural losses, and reconstruction.
- Loader for common MMSA-style pickle files (`text_bert`, `audio`, `vision`, `regression_labels`).
- Synthetic dataset and CPU smoke test that require no external data or pretrained models.
- Training, evaluation, multi-seed aggregation, corruption testing, factor export, and linear-probe scripts.
- Unit tests, GitHub Actions CI, method-to-code mapping, and reproducibility notes.
- Configurations for MOSI/MOSEI aligned and unaligned settings, CH-SIMSv2, and synthetic debugging.

## Quick start

### 1. Environment

```bash
conda create -n qfsd python=3.10 -y
conda activate qfsd
pip install -e .
```

For BERT token inputs, also install the optional dependency:

```bash
pip install -e '.[bert]'
```

### 2. CPU smoke test

```bash
python scripts/smoke_test.py
pytest -q
```

### 3. Train on an MMSA pickle

Edit `configs/mosi_aligned.yaml` or pass a data path:

```bash
python scripts/train.py \
  --config configs/mosi_aligned.yaml \
  --data-path /path/to/MOSI/Processed/aligned_50.pkl
```

Run five seeds:

```bash
python scripts/run_seeds.py \
  --config configs/mosi_aligned.yaml \
  --data-path /path/to/aligned_50.pkl \
  --seeds 1111 1112 1113 1114 1115
```

Evaluate a checkpoint:

```bash
python scripts/evaluate.py \
  --checkpoint runs/mosi_aligned/seed_1111/best.pt \
  --split test
```

## Expected MMSA pickle schema

Each split should contain most of the following fields:

```python
{
  "train": {
    "text_bert": float32[N, 3, T_text],  # ids, mask, token types
    # or "text": float32[N, T_text, D_text]
    "audio": float32[N, T_audio, D_audio],
    "vision": float32[N, T_vision, D_vision],
    "regression_labels": float32[N, 1],
    "id": [...],
    "raw_text": [...],
    "audio_lengths": int[N],             # optional
    "vision_lengths": int[N]             # optional
  },
  "valid": {...},
  "test": {...}
}
```

See `docs/DATA_FORMAT.md` and `scripts/inspect_pickle.py`.

## Reconstruction status

The following choices are explicit reconstruction decisions because the current paper did not preserve exact values:

- default factor width, attention depth, dropout, and loss coefficients;
- sequence reduction for long unaligned audio/vision streams;
- the exact factor encoder MLP topology;
- pair-trust aggregation default (geometric mean);
- warm-up duration before MBSA/NGRF activation.

All are configurable. See `docs/RECONSTRUCTION_NOTES.md`.

## Relationship to prior work

The implementation is newly written. No EMOE source file is redistributed because that repository does not currently expose a license file. The supplied MIT-licensed DLF repository was used to understand the public MMSA data schema and common training conventions, but this codebase does not copy its model source. TSD and FUSE-Net were reconstructed from their papers because no official public implementation was located during the reconstruction.

Relevant sources:

- DLF: <https://github.com/pwang322/DLF>
- EMOE: <https://github.com/fuyyyyy/EMOE>
- MMSA: <https://github.com/thuiar/MMSA>
- TSD paper: *Tri-Subspaces Disentanglement for Multimodal Sentiment Analysis*
- FUSE-Net paper: *Factorize, Reconstruct, Enhance: A Unified Framework for Multimodal Sentiment Analysis*

## Citation

Use the manuscript citation in `CITATION.cff` after replacing placeholder metadata.

## License

MIT. See `LICENSE` and `NOTICE.md`.

## v0.9 frozen-backbone decision correction

v0.9 caches a retained v0.7 LFHE checkpoint and trains only a bounded
regression/ordinal/sign correction head. The QFSD backbone is never updated.
See `docs/V09_FROZEN_BACKBONE_DUAL_DECISION_CN.md`. The supplied MOSI sweep is
explicitly test-exposed and must not be reported as an untouched holdout result.


## v0.10: Test-exposed hard-case sign selector

QFSD v0.10 adds a source-grouped, cross-fitted near-zero sign selector on top
of frozen v0.9 artifacts. The official test labels are used for fitting, model
selection, and threshold selection. This is an explicit test-oracle artifact,
not an untouched holdout result.

```bash
bash paratera/33_run_mosi_aligned_v10_sign_selector.sh
bash paratera/34_show_v10_result.sh
```
