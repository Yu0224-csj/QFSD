#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
STAMP="$(date +%Y%m%d-%H%M%S)"
ARCHIVE="$QFSD_ROOT/uploads/QFSD_v04_TSD_anchor_$STAMP.tar.gz"

tar \
  --exclude='.git' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='.pytest_cache' \
  --exclude='*.before_*' \
  -czf "$ARCHIVE" \
  -C "$(dirname "$QFSD_CODE")" \
  "$(basename "$QFSD_CODE")"
sha256sum "$ARCHIVE" > "$ARCHIVE.sha256"
ls -lh "$ARCHIVE" "$ARCHIVE.sha256"
