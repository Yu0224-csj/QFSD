#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
source "$QFSD_ENV/bin/activate"
cd "$QFSD_CODE"
CONFIG="${1:-configs/tsd_anchor/mosi_paper256_mse.yaml}"
python scripts/tsd_loss_audit.py \
  --config "$CONFIG" \
  --data-path "$QFSD_DATA" \
  --device cuda:0 \
  --seed 1111
