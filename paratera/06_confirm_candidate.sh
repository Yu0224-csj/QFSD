#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 ]]; then
  echo "Usage: bash paratera/06_confirm_candidate.sh configs/v03/mosi_anchor.yaml"
  exit 2
fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
source "$QFSD_ENV/bin/activate"
cd "$QFSD_CODE"
CONFIG="$1"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$QFSD_RUNS/v03_confirm_$STAMP"
mkdir -p "$OUT"
python -u scripts/run_seeds.py \
  --config "$CONFIG" \
  --data-path "$QFSD_DATA" \
  --device cuda:0 \
  --output-root "$OUT" \
  --seeds 1111 1112 1113 \
  --validation-only \
  2>&1 | tee "$OUT/confirm_console.log"
