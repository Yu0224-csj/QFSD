#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
MODE="${1:---dry-run}"

mapfile -t FILES < <(
  find "$QFSD_RUNS" -type f -name best.pt \
    ! -path '*/final_tsd_anchor_*/*' \
    ! -path '*/final_mosi_aligned_*/*' \
    | sort
)

TOTAL=0
for file in "${FILES[@]}"; do
  size=$(stat -c '%s' "$file")
  TOTAL=$((TOTAL + size))
  printf '%10.3f GiB  %s\n' "$(awk -v n="$size" 'BEGIN{print n/1024/1024/1024}')" "$file"
done
printf '\nTotal removable: %.3f GiB\n' "$(awk -v n="$TOTAL" 'BEGIN{print n/1024/1024/1024}')"

if [[ "$MODE" == "--apply" ]]; then
  for file in "${FILES[@]}"; do
    rm -f -- "$file"
  done
  sync
  echo "Development checkpoints removed. Metrics/config/history/logs were retained."
  df -h /root/shared-nvme
else
  echo "Dry run only. Use '$0 --apply' to delete the listed checkpoints."
fi
