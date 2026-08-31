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
OUT="$ROOT/runs/exposed_oracle_mosi_aligned_v08_$STAMP"
mkdir -p "$OUT"
echo "$OUT" > "$ROOT/runs/exposed_oracle_mosi_aligned_v08.latest"

cat <<'EOF'
======================================================================
QFSD v0.8 CRE — EXPOSED-TEST ORACLE DEVELOPMENT RUN
The official MOSI test split is evaluated every epoch and may select
checkpoints. This is a test-exposed reconstruction/upper-bound run, not
an untouched holdout result. Keep this label with every derived number.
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
  --keep-checkpoints 2 \
  --configs \
    configs/oracle_exposed_v08/mosi_cre_all_top2.yaml \
    configs/oracle_exposed_v08/mosi_cre_sharp_top1.yaml \
    configs/oracle_exposed_v08/mosi_cre_language_pair.yaml \
    configs/oracle_exposed_v08/mosi_cre_pair_private_fused.yaml \
    configs/oracle_exposed_v08/mosi_cre_boundary.yaml \
    configs/oracle_exposed_v08/mosi_cre_utility_strong.yaml

python -u scripts/scan_oracle_epoch_frontier.py "$OUT" --top 12 \
  | tee "$OUT/oracle_epoch_frontier.txt"

printf '\nOutput: %s\n' "$OUT"
printf 'Ranking: %s\n' "$OUT/oracle_ranking.csv"
printf 'Frontier: %s\n' "$OUT/oracle_epoch_frontier.txt"
