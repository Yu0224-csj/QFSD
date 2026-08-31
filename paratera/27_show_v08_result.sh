#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/shared-nvme/qfsd
CODE="$ROOT/code/QFSD_Paratera_MOSI_Aligned"
OUT="$(cat "$ROOT/runs/exposed_oracle_mosi_aligned_v08.latest")"
python - "$OUT/oracle_ranking.csv" <<'PY'
import csv
import sys
rows = list(csv.DictReader(open(sys.argv[1], encoding='utf-8')))
print(
    f"{'rank':>4} {'config':48s} {'seed':>5} {'ep':>4} "
    f"{'MAE':>8} {'Corr':>8} {'Acc7':>7} {'Acc2':>7} {'F1':>7} "
    f"{'pass':>5} {'deficit':>9}"
)
print('-' * 124)
for row in rows:
    print(
        f"{row['rank']:>4} {row['config'][-48:]:48s} {row['seed']:>5} "
        f"{row['best_epoch']:>4} {float(row['MAE']):8.4f} "
        f"{float(row['Corr']):8.4f} {100*float(row['Acc7']):7.2f} "
        f"{100*float(row['Acc2_posneg']):7.2f} "
        f"{100*float(row['F1_posneg']):7.2f} {row['pass_count']:>5} "
        f"{float(row['target_deficit']):9.4f}"
    )
PY
printf '\n%s\n' "$(tail -n 8 "$OUT/oracle_epoch_frontier.txt")"

BEST_RUN="$(python - "$OUT/oracle_ranking.json" <<'PY'
import json, sys
rows=json.load(open(sys.argv[1], encoding='utf-8'))
print(rows[0]['run_dir'])
PY
)"
printf '\nBEST_RUN=%s\n' "$BEST_RUN"
if [ -s "$BEST_RUN/test_predictions.npz" ]; then
  python "$CODE/scripts/report_cre.py" "$BEST_RUN/test_predictions.npz"
else
  echo "Best test_predictions.npz was pruned; rerun with --keep-checkpoints or inspect the retained leader."
fi
