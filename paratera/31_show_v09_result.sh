#!/usr/bin/env bash
set -euo pipefail

ROOT=${QFSD_ROOT:-/root/shared-nvme/qfsd}
CODE=${QFSD_CODE:-$ROOT/code/QFSD_Paratera_MOSI_Aligned}
ENV=${QFSD_ENV:-$ROOT/envs/qfsd-py22}
source "$ENV/bin/activate"
cd "$CODE"

OUT="$(cat "$ROOT/runs/exposed_oracle_mosi_aligned_v09.latest")"
RANKING="$OUT/oracle_ranking.csv"
if [ ! -s "$RANKING" ]; then
  echo "Ranking not found: $RANKING" >&2
  exit 2
fi

python - "$RANKING" <<'PY'
import csv
import sys
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
print(
    f"{'rank':>4} {'config':48s} {'seed':>5} {'ep':>4} "
    f"{'MAE':>8} {'Corr':>8} {'Acc7':>7} {'Acc2':>7} {'F1':>7} "
    f"{'pass':>5} {'deficit':>9}"
)
print("-" * 126)
for row in rows:
    config = row['config'][-48:]
    print(
        f"{row['rank']:>4} {config:48s} {row['seed']:>5} "
        f"{row['best_epoch']:>4} {float(row['MAE']):8.4f} "
        f"{float(row['Corr']):8.4f} {100*float(row['Acc7']):7.2f} "
        f"{100*float(row['Acc2_posneg']):7.2f} "
        f"{100*float(row['F1_posneg']):7.2f} "
        f"{row['pass_count']:>5} {float(row['target_deficit']):9.5f}"
    )
PY

if [ -s "$OUT/oracle_epoch_frontier.txt" ]; then
  echo
  tail -n 35 "$OUT/oracle_epoch_frontier.txt"
fi

BEST_RUN="$(python - "$OUT/oracle_ranking.json" <<'PY'
import json
import sys
rows = json.load(open(sys.argv[1], encoding='utf-8'))
for row in rows:
    run = row.get('run_dir', '')
    if run and row.get('best_epoch', 0) and row.get('config') != 'frozen_v07_baseline':
        print(run)
        break
PY
)"

if [ -n "$BEST_RUN" ] && [ -s "$BEST_RUN/test_predictions.npz" ]; then
  echo
  echo "BEST_RUN=$BEST_RUN"
  PYTHONPATH="$CODE:${PYTHONPATH:-}" \
    "$ENV/bin/python" scripts/report_frozen_decision.py \
    "$BEST_RUN/test_predictions.npz"
fi
