#!/usr/bin/env bash
set -euo pipefail
ROOT=${QFSD_ROOT:-/root/shared-nvme/qfsd}
CODE=${QFSD_CODE:-$ROOT/code/QFSD_Paratera_MOSI_Aligned}
STAMP="$(date +%Y%m%d-%H%M%S)"
ARCHIVE="$ROOT/uploads/QFSD_v09_server_$STAMP.tar.gz"

tar \
  --exclude='.git' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='.pytest_cache' \
  --exclude='*.before_*' \
  -czf "$ARCHIVE" \
  -C "$ROOT/code" QFSD_Paratera_MOSI_Aligned
sha256sum "$ARCHIVE" > "$ARCHIVE.sha256"
ls -lh "$ARCHIVE" "$ARCHIVE.sha256"
