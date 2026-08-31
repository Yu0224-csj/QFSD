#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 ]]; then
  echo "Usage: bash paratera/07_final_five_seeds.sh configs/v03/mosi_anchor.yaml"
  exit 2
fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
source "$QFSD_ENV/bin/activate"
cd "$QFSD_CODE"
CONFIG="$1"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$QFSD_RUNS/v03_final_$STAMP"
mkdir -p "$OUT"
python -u scripts/run_seeds.py \
  --config "$CONFIG" \
  --data-path "$QFSD_DATA" \
  --device cuda:0 \
  --output-root "$OUT" \
  --seeds 1111 1112 1113 1114 1115 \
  2>&1 | tee "$OUT/final_console.log"

echo
find "$OUT" -name aggregate_test.json -print
