#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
source "$QFSD_ENV/bin/activate"
cd "$QFSD_CODE"
python -m pip install -e . --no-deps
python -m compileall -q qfsd scripts
pytest -q
python scripts/smoke_test.py --fast
echo "QFSD v0.3 installation and validation completed."
echo "Code: $QFSD_CODE"
