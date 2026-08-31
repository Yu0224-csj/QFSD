#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
source "$QFSD_ENV/bin/activate"
cd "$QFSD_CODE"

CONFIG="${1:-configs/tsd_anchor/mosi_paper128_mse.yaml}"
SEED="${2:-1111}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="$QFSD_RUNS/tsd_anchor_repro_check_${STAMP}"
mkdir -p "$OUT/repeat_a" "$OUT/repeat_b"
echo "$OUT" > "$QFSD_RUNS/tsd_anchor_repro_check.latest"

run_once() {
  local target="$1"
  env \
    PYTHONHASHSEED="$SEED" \
    CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    python -u scripts/train_tsd_anchor.py \
      --config "$CONFIG" \
      --data-path "$QFSD_DATA" \
      --seed "$SEED" \
      --device cuda:0 \
      --output-dir "$target" \
      --set training.evaluate_test=false \
      --set training.epochs=5 \
      --set training.early_stop_patience=5 \
      2>&1 | tee "$target/console.log"
}

run_once "$OUT/repeat_a"
run_once "$OUT/repeat_b"

python - "$OUT/repeat_a" "$OUT/repeat_b" <<'PY'
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

left = Path(sys.argv[1])
right = Path(sys.argv[2])
failures: list[str] = []

# Wall-clock duration is intentionally excluded.
a = pd.read_csv(left / "history.csv").drop(columns=["seconds"], errors="ignore")
b = pd.read_csv(right / "history.csv").drop(columns=["seconds"], errors="ignore")
if list(a.columns) != list(b.columns) or a.shape != b.shape:
    failures.append(f"history shape/columns differ: {a.shape} vs {b.shape}")
else:
    for column in a.columns:
        av = a[column].to_numpy()
        bv = b[column].to_numpy()
        if not np.array_equal(av, bv):
            if np.issubdtype(av.dtype, np.number):
                diff = float(np.nanmax(np.abs(av.astype(float) - bv.astype(float))))
                failures.append(f"history column {column} differs; max_abs={diff}")
            else:
                failures.append(f"history column {column} differs")

pa = np.load(left / "valid_predictions.npz", allow_pickle=True)
pb = np.load(right / "valid_predictions.npz", allow_pickle=True)
for key in ("prediction", "target", "ids"):
    if not np.array_equal(pa[key], pb[key]):
        if key == "prediction":
            diff = float(np.max(np.abs(pa[key] - pb[key])))
            failures.append(f"valid prediction differs; max_abs={diff}")
        else:
            failures.append(f"valid {key} differs")

ma = json.loads((left / "metrics.json").read_text())
mb = json.loads((right / "metrics.json").read_text())
if ma != mb:
    failures.append("metrics.json differs")

ca = torch.load(left / "best.pt", map_location="cpu")
cb = torch.load(right / "best.pt", map_location="cpu")
sa = ca["model"]
sb = cb["model"]
if sa.keys() != sb.keys():
    failures.append("checkpoint model keys differ")
else:
    for key in sa:
        if not torch.equal(sa[key], sb[key]):
            diff = float((sa[key].float() - sb[key].float()).abs().max())
            failures.append(f"checkpoint tensor {key} differs; max_abs={diff}")
            break

if failures:
    print("STRICT TSD ANCHOR REPRODUCIBILITY CHECK FAILED")
    for item in failures:
        print("-", item)
    raise SystemExit(1)

print("STRICT TSD ANCHOR REPRODUCIBILITY CHECK PASSED")
print("The two independent seed runs are bitwise identical except wall-clock time.")
PY
