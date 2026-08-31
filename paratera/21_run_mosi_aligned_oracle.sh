#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/shared-nvme/qfsd
CODE="$ROOT/code/QFSD_Paratera_MOSI_Aligned"
DATA="$ROOT/data/MMSA/MOSI/Processed/aligned_50.pkl"
ENV="$ROOT/envs/qfsd-py22"

source "$ENV/bin/activate"
source "$CODE/paratera/env.sh"
cd "$CODE"

if [ ! -s "$DATA" ]; then
  echo "Missing data: $DATA" >&2
  exit 2
fi

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$ROOT/runs/exposed_oracle_mosi_aligned_$STAMP"
mkdir -p "$OUT"
echo "$OUT" > "$ROOT/runs/exposed_oracle_mosi_aligned.latest"

cat <<'EOF'
======================================================================
EXPOSED-TEST ORACLE DEVELOPMENT RUN
The official MOSI test split is evaluated every epoch and may select
checkpoints. This is not a clean holdout result and must be labeled as
an oracle/legacy-protocol diagnostic in every exported artifact.
======================================================================
EOF

python -u scripts/run_exposed_oracle_sweep.py \
  --data-path "$DATA" \
  --device cuda:0 \
  --output-root "$OUT" \
  --seeds 1111 \
  --target-mae 0.701 \
  --target-acc7 48.8 \
  --target-acc2 86.3 \
  --target-f1 86.3 \
  --keep-checkpoints 1 \
  --configs \
    configs/oracle_exposed/mosi_tsd_freeze2_mae.yaml \
    configs/oracle_exposed/mosi_tsd_freeze2_balanced.yaml \
    configs/oracle_exposed/mosi_tsd_nofreeze_balanced.yaml \
    configs/oracle_exposed/mosi_tsd_freeze2_l1_balanced.yaml \
    configs/oracle_exposed/mosi_qfsd_core_l1_balanced.yaml \
    configs/oracle_exposed/mosi_qfsd_anchor_l1_balanced.yaml

printf '\nOutput: %s\n' "$OUT"
printf 'Ranking: %s\n' "$OUT/oracle_ranking.csv"
