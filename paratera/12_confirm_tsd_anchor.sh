#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
source "$QFSD_ENV/bin/activate"
cd "$QFSD_CODE"

CONFIG="${1:-configs/tsd_anchor/mosi_paper256_mse.yaml}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$QFSD_RUNS/tsd_anchor_confirm_$STAMP"
mkdir -p "$OUT"
echo "$OUT" > "$QFSD_RUNS/tsd_anchor_confirm.latest"

python -u scripts/run_tsd_anchor_seeds.py \
  --config "$CONFIG" \
  --data-path "$QFSD_DATA" \
  --device cuda:0 \
  --output-root "$OUT" \
  --seeds 1111 1112 1113 \
  --validation-only \
  --prune-checkpoints
