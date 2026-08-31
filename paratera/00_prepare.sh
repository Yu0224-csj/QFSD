#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"

mkdir -p "$QFSD_ROOT"/{code,data/MMSA/MOSI/Processed,envs,runs,cache,uploads,logs}

echo "== GPU =="
nvidia-smi || true

echo "== Base Python / PyTorch =="
python3 - <<'PY'
import sys, torch
print('python:', sys.version)
print('torch:', torch.__version__)
print('cuda available:', torch.cuda.is_available())
print('torch cuda:', torch.version.cuda)
if torch.cuda.is_available():
    print('gpu:', torch.cuda.get_device_name(0))
    print('capability:', torch.cuda.get_device_capability(0))
PY

if [[ ! -d "$QFSD_ENV" ]]; then
  python3 -m venv --system-site-packages "$QFSD_ENV"
fi
source "$QFSD_ENV/bin/activate"
python -m pip install --upgrade pip setuptools wheel
# Do not reinstall torch: reuse the PyTorch 2.2 image supplied by the cloud.
python -m pip install \
  'numpy<2' 'scipy==1.12.0' 'scikit-learn==1.4.2' 'pandas==2.2.2' \
  'PyYAML==6.0.2' 'tqdm==4.66.5' 'matplotlib==3.8.4' \
  'transformers==4.40.2' 'tokenizers==0.19.1' 'sentencepiece==0.2.0' \
  'pytest==8.3.2' 'gdown==5.2.0'

cd "$QFSD_CODE"
python -m pip install -e . --no-deps

echo "== Installed environment =="
python - <<'PY'
import sys, torch, transformers, numpy, sklearn
print('python:', sys.version.split()[0])
print('torch:', torch.__version__)
print('transformers:', transformers.__version__)
print('numpy:', numpy.__version__)
print('sklearn:', sklearn.__version__)
print('cuda:', torch.cuda.is_available(), torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit('ERROR: CUDA is not available. Do not start the paid training run.')
print('gpu:', torch.cuda.get_device_name(0))
PY

python -m compileall -q qfsd scripts tests
pytest -q
python scripts/smoke_test.py --fast

echo
printf 'Preparation complete.\nCode: %s\nData expected at: %s\nRuns: %s\n' "$QFSD_CODE" "$QFSD_DATA" "$QFSD_RUNS"
