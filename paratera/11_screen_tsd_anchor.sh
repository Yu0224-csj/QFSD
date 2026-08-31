#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
source "$QFSD_ENV/bin/activate"
cd "$QFSD_CODE"

mkdir -p "$QFSD_ROOT/logs" "$QFSD_RUNS"
STAMP="$(date +%Y%m%d-%H%M%S)"
LOG="$QFSD_ROOT/logs/tsd_anchor_screen_${STAMP}.log"

echo "$LOG" > "$QFSD_ROOT/logs/tsd_anchor_screen.latest_log"

python -u scripts/screen_tsd_anchor.py \
  --data-path "$QFSD_DATA" \
  --device cuda:0 \
  --seed 1111 \
  --output-root "$QFSD_RUNS" \
  2>&1 | tee "$LOG"

LATEST="$(find "$QFSD_RUNS" -maxdepth 1 -type d -name 'tsd_anchor_screen_*' | sort | tail -n 1)"
echo "$LATEST" > "$QFSD_RUNS/tsd_anchor_screen.latest"
echo "TSD anchor screening finished: $LATEST"
