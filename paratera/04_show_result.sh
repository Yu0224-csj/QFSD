#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
LATEST="$QFSD_RUNS/mosi_aligned/latest"
if [[ ! -e "$LATEST" ]]; then
  echo "No latest run symlink found: $LATEST"
  exit 1
fi
REAL="$(readlink -f "$LATEST")"
echo "Run: $REAL"
if [[ -f "$REAL/pid.txt" ]]; then
  PID="$(cat "$REAL/pid.txt")"
  ps -fp "$PID" || true
fi
[[ -f "$REAL/history.csv" ]] && tail -n 8 "$REAL/history.csv" || true
[[ -f "$REAL/metrics.json" ]] && cat "$REAL/metrics.json" || echo "metrics.json not written yet"
