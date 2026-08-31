#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 6 ]; then
  echo "Usage: $0 DATA_PATH TARGET_MAE TARGET_ACC7 TARGET_ACC2 TARGET_F1 CONFIG [CONFIG ...]" >&2
  exit 2
fi

ROOT=/root/shared-nvme/qfsd
CODE="$ROOT/code/QFSD_Paratera_MOSI_Aligned"
ENV="$ROOT/envs/qfsd-py22"
DATA="$1"; shift
TARGET_MAE="$1"; shift
TARGET_ACC7="$1"; shift
TARGET_ACC2="$1"; shift
TARGET_F1="$1"; shift
CONFIGS=("$@")

source "$ENV/bin/activate"
source "$CODE/paratera/env.sh"
cd "$CODE"

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$ROOT/runs/exposed_oracle_custom_$STAMP"
mkdir -p "$OUT"
echo "$OUT" > "$ROOT/runs/exposed_oracle_custom.latest"

python -u scripts/run_exposed_oracle_sweep.py \
  --data-path "$DATA" \
  --device cuda:0 \
  --output-root "$OUT" \
  --seeds 1111 1112 1113 1114 1115 \
  --target-mae "$TARGET_MAE" \
  --target-acc7 "$TARGET_ACC7" \
  --target-acc2 "$TARGET_ACC2" \
  --target-f1 "$TARGET_F1" \
  --keep-checkpoints 1 \
  --stop-on-first-pass \
  --configs "${CONFIGS[@]}"

printf '\nOutput: %s\n' "$OUT"
