#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/shared-nvme/qfsd
CODE="$ROOT/code/QFSD_Paratera_MOSI_Aligned"
DATA="$ROOT/data/MMSA/MOSEI/Processed/aligned_50.pkl"
ENV="$ROOT/envs/qfsd-py22"

source "$ENV/bin/activate"
source "$CODE/paratera/env.sh"
cd "$CODE"

if [ ! -s "$DATA" ]; then
  echo "Missing MOSEI aligned data: $DATA" >&2
  exit 2
fi

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$ROOT/runs/mosei_generalization_cv_seed1111_$STAMP"
LOG="$ROOT/logs/mosei_generalization_cv_seed1111_$STAMP.log"
mkdir -p "$OUT"

echo "$OUT" > "$ROOT/runs/mosei_generalization_cv.latest"
echo "$LOG" > "$ROOT/logs/mosei_generalization_cv.latest_log"

python -u scripts/audit_mmsa_splits.py --data-path "$DATA" --splits train valid \
  | tee "$OUT/development_split_audit.txt"

python -u scripts/tsd_cv_ensemble.py \
  --config configs/tsd_anchor/mosei_generalization_cv.yaml \
  --data-path "$DATA" \
  --seed 1111 \
  --folds 3 \
  --device cuda:0 \
  --output-dir "$OUT" \
  --evaluate-test \
  --prune-checkpoints \
  2>&1 | tee "$LOG"
