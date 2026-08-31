#!/usr/bin/env bash
# Shared, persistent paths for Paratera container instances.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export QFSD_ROOT="${QFSD_ROOT:-/root/shared-nvme/qfsd}"
export QFSD_CODE="${QFSD_CODE:-$(cd "$HERE/.." && pwd)}"
export QFSD_DATA="${QFSD_DATA:-$QFSD_ROOT/data/MMSA/MOSI/Processed/aligned_50.pkl}"
export QFSD_ENV="${QFSD_ENV:-$QFSD_ROOT/envs/qfsd-py22}"
export QFSD_RUNS="${QFSD_RUNS:-$QFSD_ROOT/runs}"
export HF_HOME="${HF_HOME:-$QFSD_ROOT/cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$QFSD_ROOT/cache/torch}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$QFSD_ROOT/cache/pip}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$QFSD_ROOT/cache/xdg}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
