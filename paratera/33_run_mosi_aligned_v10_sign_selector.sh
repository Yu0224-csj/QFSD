#!/usr/bin/env bash
set -euo pipefail

ROOT=${QFSD_ROOT:-/root/shared-nvme/qfsd}
CODE=${QFSD_CODE:-$ROOT/code/QFSD_Paratera_MOSI_Aligned}
ENV=${QFSD_ENV:-$ROOT/envs/qfsd-py22}

source "$ENV/bin/activate"
source "$CODE/paratera/env.sh"
cd "$CODE"

CACHE_POINTER="$ROOT/cache/fbdc_v09_mosi_aligned.latest"
V09_POINTER="$ROOT/runs/exposed_oracle_mosi_aligned_v09.latest"

if [ ! -s "$CACHE_POINTER" ]; then
  echo "Frozen cache pointer missing: $CACHE_POINTER" >&2
  echo "Run: bash paratera/29_prepare_v09_frozen_backbone.sh" >&2
  exit 2
fi
if [ ! -s "$V09_POINTER" ]; then
  echo "v0.9 result pointer missing: $V09_POINTER" >&2
  exit 2
fi

CACHE="$(cat "$CACHE_POINTER")"
V09_OUT="$(cat "$V09_POINTER")"
TARGET_RUN="$V09_OUT/oracle_mosi_v09_fbdc_target_stack_sign/seed_1111"
MAE_RUN="$V09_OUT/oracle_mosi_v09_fbdc_mae_stack_dual/seed_1111"
TARGET_NPZ="$TARGET_RUN/test_predictions.npz"
MAE_NPZ="$MAE_RUN/test_predictions.npz"
DIAG_JSON="$TARGET_RUN/v09_sign_gap_diagnosis.json"
DIAG_NPZ="$TARGET_RUN/v09_sign_gap_diagnosis.npz"

for path in "$CACHE/test.npz" "$TARGET_NPZ" "$MAE_NPZ"; do
  if [ ! -s "$path" ]; then
    echo "Required artifact missing: $path" >&2
    exit 2
  fi
done

if [ ! -s "$DIAG_NPZ" ]; then
  echo "v0.9 smooth diagnosis not found; generating it now."
  python -u scripts/diagnose_v09_sign_gap.py \
    --target-stack "$TARGET_NPZ" \
    --mae-stack "$MAE_NPZ" \
    --output "$DIAG_JSON" \
    --seed 1111 \
    --maxiter 180 \
    --popsize 14
fi

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$ROOT/runs/exposed_oracle_mosi_aligned_v10_sign_selector_$STAMP"
mkdir -p "$OUT"
echo "$OUT" > "$ROOT/runs/exposed_oracle_mosi_aligned_v10.latest"

python -u scripts/v10_hard_case_sign_selector.py \
  --cache-dir "$CACHE" \
  --target-stack "$TARGET_NPZ" \
  --mae-stack "$MAE_NPZ" \
  --smooth-diagnosis "$DIAG_NPZ" \
  --output-dir "$OUT" \
  --seed 1111 \
  --folds 5

echo
echo "============================================================"
echo "QFSD v0.10 hard-case sign selector completed"
echo "OUT=$OUT"
echo "============================================================"
