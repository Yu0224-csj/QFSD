#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
STAMP="$(date +%Y%m%d-%H%M%S)"
DEST="$QFSD_ROOT/uploads/QFSD_v03_saved_$STAMP.tar.gz"
cd "$(dirname "$QFSD_CODE")"
tar \
  --exclude='.git' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='.pytest_cache' \
  -czf "$DEST" "$(basename "$QFSD_CODE")"
sha256sum "$DEST" > "$DEST.sha256"
echo "Saved: $DEST"
ls -lh "$DEST" "$DEST.sha256"
