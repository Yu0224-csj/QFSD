#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/shared-nvme/qfsd
CODE="$ROOT/code/QFSD_Paratera_MOSI_Aligned"
ENV="$ROOT/envs/qfsd-py22"

source "$ENV/bin/activate"
source "$CODE/paratera/env.sh"
cd "$CODE"

CONFIG="${1:-configs/tsd_anchor/mosi_gradbalanced128_mse.yaml}"

python -u scripts/tsd_gradient_audit.py \
  --config "$CONFIG" \
  --data-path "$QFSD_DATA" \
  --device cuda:0 \
  --seed 1111 \
  --batches 3
