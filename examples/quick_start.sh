#!/usr/bin/env bash
set -euo pipefail

pip install -e .
python scripts/smoke_test.py --fast
python scripts/train.py --config configs/synthetic.yaml --output-dir runs/example
python scripts/evaluate.py --checkpoint runs/example/best.pt --split test
