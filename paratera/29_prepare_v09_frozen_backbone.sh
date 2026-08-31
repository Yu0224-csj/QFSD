#!/usr/bin/env bash
set -euo pipefail

ROOT=${QFSD_ROOT:-/root/shared-nvme/qfsd}
CODE=${QFSD_CODE:-$ROOT/code/QFSD_Paratera_MOSI_Aligned}
DATA=${QFSD_DATA:-$ROOT/data/MMSA/MOSI/Processed/aligned_50.pkl}
ENV=${QFSD_ENV:-$ROOT/envs/qfsd-py22}

source "$ENV/bin/activate"
source "$CODE/paratera/env.sh"
cd "$CODE"

if [ ! -s "$DATA" ]; then
  echo "Missing MOSI aligned data: $DATA" >&2
  exit 2
fi

find_backbone() {
  python - "$ROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
candidates = []
pointer = root / "runs/exposed_oracle_mosi_aligned_v07.latest"
if pointer.is_file():
    try:
        candidates.append(Path(pointer.read_text().strip()))
    except Exception:
        pass
candidates.extend(sorted((root / "runs").glob("exposed_oracle_mosi_aligned_v07_*")))
for output in reversed(candidates):
    ranking = output / "oracle_ranking.json"
    if not ranking.is_file():
        continue
    try:
        rows = json.loads(ranking.read_text())
    except Exception:
        continue
    preferred = [
        row for row in rows
        if "mosi_lfhe_soft_router" in str(row.get("config", ""))
    ]
    for row in preferred + rows:
        run = Path(row.get("run_dir", ""))
        checkpoint = run / "best.pt"
        if checkpoint.is_file() and checkpoint.stat().st_size > 0:
            print(run)
            raise SystemExit(0)
raise SystemExit(1)
PY
}

BACKBONE_RUN=${BACKBONE_RUN:-}
if [ -z "$BACKBONE_RUN" ]; then
  BACKBONE_RUN="$(find_backbone || true)"
fi

if [ -z "$BACKBONE_RUN" ] || [ ! -s "$BACKBONE_RUN/best.pt" ]; then
  echo "No retained v0.7 LFHE soft-router checkpoint was found. Rebuilding it once." >&2
  STAMP="$(date +%Y%m%d-%H%M%S)"
  REBUILD="$ROOT/runs/v09_backbone_rebuild_v07_$STAMP"
  mkdir -p "$REBUILD"
  python -u scripts/run_exposed_oracle_sweep.py \
    --data-path "$DATA" \
    --device cuda:0 \
    --output-root "$REBUILD" \
    --seeds 1111 \
    --target-mae 0.701 \
    --target-acc7 48.8 \
    --target-acc2 86.3 \
    --target-f1 86.3 \
    --keep-checkpoints 1 \
    --configs configs/oracle_exposed_v07/mosi_lfhe_soft_router.yaml
  BACKBONE_RUN="$REBUILD/oracle_mosi_v07_lfhe_soft_router/seed_1111"
fi

CHECKPOINT="$BACKBONE_RUN/best.pt"
if [ ! -s "$CHECKPOINT" ]; then
  echo "Backbone checkpoint is still missing: $CHECKPOINT" >&2
  exit 3
fi

HASH="$(sha256sum "$CHECKPOINT" | awk '{print substr($1,1,16)}')"
CACHE="$ROOT/cache/fbdc_v09_mosi_aligned_${HASH}"
mkdir -p "$CACHE"

if [ ! -s "$CACHE/cache_manifest.json" ] || [ ! -s "$CACHE/test.npz" ]; then
  echo "Exporting frozen v0.7 LFHE features"
  echo "Backbone run: $BACKBONE_RUN"
  echo "Cache:        $CACHE"
  python -u scripts/export_frozen_lfhe_features.py \
    --checkpoint "$CHECKPOINT" \
    --data-path "$DATA" \
    --output-dir "$CACHE" \
    --device cuda:0 \
    --num-workers 0
else
  echo "Reusing existing frozen feature cache: $CACHE"
fi

echo "$CACHE" > "$ROOT/cache/fbdc_v09_mosi_aligned.latest"
echo "$BACKBONE_RUN" > "$ROOT/runs/fbdc_v09_backbone_run.latest"

echo
printf 'Backbone run: %s\n' "$BACKBONE_RUN"
printf 'Checkpoint:   %s\n' "$CHECKPOINT"
printf 'Cache:        %s\n' "$CACHE"
