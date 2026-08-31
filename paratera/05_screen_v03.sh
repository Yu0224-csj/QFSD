#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
source "$QFSD_ENV/bin/activate"
cd "$QFSD_CODE"

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$QFSD_RUNS/v03_screen_$STAMP"
mkdir -p "$OUT"

echo "$OUT" > "$QFSD_RUNS/v03_latest_screen.txt"
python -u scripts/screen_v03.py \
  --data-path "$QFSD_DATA" \
  --device cuda:0 \
  --output-root "$OUT" \
  --seeds 1111 \
  --resume \
  2>&1 | tee "$OUT/screen_console.log"

echo
cat "$OUT/screen_ranking.csv"
