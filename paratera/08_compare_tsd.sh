#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 ]]; then
  echo "Usage: bash paratera/08_compare_tsd.sh /path/to/aggregate_test.json"
  exit 2
fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
source "$QFSD_ENV/bin/activate"
cd "$QFSD_CODE"
python scripts/compare_tsd.py "$1"
