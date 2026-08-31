#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
source "$QFSD_ENV/bin/activate"
cd "$QFSD_CODE"

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$QFSD_RUNS/mosi_aligned/seed_1111_$STAMP"
mkdir -p "$OUT"

nohup python -u scripts/train.py \
  --config configs/mosi_aligned_4090.yaml \
  --data-path "$QFSD_DATA" \
  --seed 1111 \
  --device cuda:0 \
  --output-dir "$OUT" \
  > "$OUT/console.log" 2>&1 &
PID=$!
echo "$PID" > "$OUT/pid.txt"
ln -sfn "$OUT" "$QFSD_RUNS/mosi_aligned/latest"

echo "Started PID=$PID"
echo "Run dir: $OUT"
echo "Monitor: tail -f '$OUT/console.log'"
echo "GPU: watch -n 2 nvidia-smi"
