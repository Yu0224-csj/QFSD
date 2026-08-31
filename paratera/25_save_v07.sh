#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/shared-nvme/qfsd
CODE="$ROOT/code/QFSD_Paratera_MOSI_Aligned"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$ROOT/uploads/QFSD_v07_saved_$STAMP.tar.gz"
tar \
  --exclude='.git' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='.pytest_cache' \
  --exclude='*.before_*' \
  -czf "$OUT" \
  -C "$ROOT/code" QFSD_Paratera_MOSI_Aligned
sha256sum "$OUT" > "$OUT.sha256"
ls -lh "$OUT" "$OUT.sha256"
