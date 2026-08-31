#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
source "$QFSD_ENV/bin/activate"
cd "$QFSD_CODE"

CONFIG="${1:-configs/tsd_anchor/mosi_paper256_mse.yaml}"
AVAILABLE_KB="$(df --output=avail /root/shared-nvme | tail -n 1 | tr -d ' ')"
if [[ "$AVAILABLE_KB" -lt 10485760 ]]; then
  echo "At least 10 GiB free space is required for five retained checkpoints." >&2
  df -h /root/shared-nvme >&2
  exit 3
fi

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$QFSD_RUNS/final_tsd_anchor_$STAMP"
mkdir -p "$OUT"
echo "$OUT" > "$QFSD_RUNS/final_tsd_anchor.latest"

python -u scripts/run_tsd_anchor_seeds.py \
  --config "$CONFIG" \
  --data-path "$QFSD_DATA" \
  --device cuda:0 \
  --output-root "$OUT" \
  --seeds 1111 1112 1113 1114 1115 \
  --set training.evaluate_test=true
