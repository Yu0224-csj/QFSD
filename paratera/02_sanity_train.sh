#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
source "$QFSD_ENV/bin/activate"
cd "$QFSD_CODE"

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$QFSD_RUNS/sanity_mosi_aligned_$STAMP"
mkdir -p "$OUT"

python -u scripts/train.py \
  --config configs/mosi_aligned_4090.yaml \
  --data-path "$QFSD_DATA" \
  --seed 1111 \
  --device cuda:0 \
  --output-dir "$OUT" \
  --set training.epochs=1 \
  --set training.factor_warmup_epochs=0 \
  --set training.batch_size=4 \
  --set training.num_workers=2 \
  --set training.early_stop_patience=1 \
  2>&1 | tee "$OUT/console.log"

echo "Sanity run saved to: $OUT"
cat "$OUT/metrics.json"
