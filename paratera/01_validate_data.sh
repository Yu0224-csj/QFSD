#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
source "$QFSD_ENV/bin/activate"
cd "$QFSD_CODE"

if [[ ! -f "$QFSD_DATA" ]]; then
  echo "ERROR: dataset not found: $QFSD_DATA"
  echo "Upload aligned_50.pkl to that exact path, then rerun."
  exit 2
fi

ls -lh "$QFSD_DATA"
echo "SHA-256:"
sha256sum "$QFSD_DATA"
echo "Official MMSA reference SHA-256 for MOSI/Processed/aligned_50.pkl:"
echo "d3994fd25681f9c7ad6e9c6596a6fe9b4beb85ff7d478ba978b124139002e5f9"

python scripts/inspect_pickle.py "$QFSD_DATA"
python - <<'PY'
from qfsd.config import load_config
from qfsd.data import build_dataloaders
cfg=load_config('configs/mosi_aligned_4090.yaml')
cfg['data']['path']='/root/shared-nvme/qfsd/data/MMSA/MOSI/Processed/aligned_50.pkl'
loaders, meta=build_dataloaders(cfg)
print('metadata:', meta)
b=next(iter(loaders['train']))
print('text:', tuple(b.text.shape), b.text.dtype)
print('audio:', tuple(b.audio.shape), b.audio.dtype)
print('vision:', tuple(b.vision.shape), b.vision.dtype)
print('labels:', tuple(b.labels.shape), float(b.labels.min()), float(b.labels.max()))
print('mask valid counts:', b.text_mask.sum(1)[:5].tolist(), b.audio_mask.sum(1)[:5].tolist(), b.vision_mask.sum(1)[:5].tolist())
assert meta['sizes']=={'train':1284,'valid':229,'test':686}, meta['sizes']
print('DATA VALIDATION PASSED')
PY
