#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/shared-nvme/qfsd
OUT="$(cat "$ROOT/runs/exposed_oracle_mosi_aligned_v07.latest")"
python - "$OUT/oracle_ranking.csv" <<'PY'
import csv
import sys
rows = list(csv.DictReader(open(sys.argv[1], encoding='utf-8')))
print(
    f"{'rank':>4} {'config':44s} {'seed':>5} {'ep':>4} "
    f"{'MAE':>8} {'Corr':>8} {'Acc7':>7} {'Acc2':>7} {'F1':>7} "
    f"{'pass':>5} {'deficit':>9}"
)
print('-' * 120)
for row in rows:
    print(
        f"{row['rank']:>4} {row['config'][-44:]:44s} {row['seed']:>5} "
        f"{row['best_epoch']:>4} {float(row['MAE']):8.4f} "
        f"{float(row['Corr']):8.4f} {100*float(row['Acc7']):7.2f} "
        f"{100*float(row['Acc2_posneg']):7.2f} "
        f"{100*float(row['F1_posneg']):7.2f} {row['pass_count']:>5} "
        f"{float(row['target_deficit']):9.4f}"
    )
PY
printf '\n%s\n' "$(tail -n 8 "$OUT/oracle_epoch_frontier.txt")"
