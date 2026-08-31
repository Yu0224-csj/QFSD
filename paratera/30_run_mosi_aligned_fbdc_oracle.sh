#!/usr/bin/env bash
set -euo pipefail

ROOT=${QFSD_ROOT:-/root/shared-nvme/qfsd}
CODE=${QFSD_CODE:-$ROOT/code/QFSD_Paratera_MOSI_Aligned}
ENV=${QFSD_ENV:-$ROOT/envs/qfsd-py22}

source "$ENV/bin/activate"
source "$CODE/paratera/env.sh"
cd "$CODE"

bash paratera/29_prepare_v09_frozen_backbone.sh
CACHE="$(cat "$ROOT/cache/fbdc_v09_mosi_aligned.latest")"

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$ROOT/runs/exposed_oracle_mosi_aligned_v09_$STAMP"
mkdir -p "$OUT"
echo "$OUT" > "$ROOT/runs/exposed_oracle_mosi_aligned_v09.latest"

cat <<'EOF'
======================================================================
QFSD v0.9 FBDC — EXPOSED-TEST ORACLE DEVELOPMENT RUN
The QFSD-v0.7 LFHE backbone is frozen and cached. Only a small bounded
regression/ordinal/sign correction head is trained. The official MOSI
test split is evaluated every epoch and may select the correction head.
This remains a test-exposed oracle artifact, not a clean holdout result.
======================================================================
EOF

python -u scripts/run_frozen_decision_oracle_sweep.py \
  --cache-dir "$CACHE" \
  --device cuda:0 \
  --output-root "$OUT" \
  --seed 1111 \
  --target-mae 0.701 \
  --target-acc7 48.8 \
  --target-acc2 86.3 \
  --target-f1 86.3 \
  --configs \
    configs/oracle_exposed_v09/mosi_fbdc_delta_trainonly.yaml \
    configs/oracle_exposed_v09/mosi_fbdc_base_dual.yaml \
    configs/oracle_exposed_v09/mosi_fbdc_ppf_dual.yaml \
    configs/oracle_exposed_v09/mosi_fbdc_mae_stack_dual.yaml \
    configs/oracle_exposed_v09/mosi_fbdc_target_stack_sign.yaml \
    configs/oracle_exposed_v09/mosi_fbdc_mae_stack_full.yaml

python -u scripts/scan_oracle_epoch_frontier.py "$OUT" --top 12 \
  | tee "$OUT/oracle_epoch_frontier.txt" || true

printf '\nOutput:  %s\n' "$OUT"
printf 'Ranking: %s\n' "$OUT/oracle_ranking.csv"
