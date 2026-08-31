#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from qfsd.frozen_decision import export_backbone_cache
from qfsd.training.checkpoint import load_checkpoint
from qfsd.utils import resolve_device, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export frozen QFSD-v0.7 LFHE features for v0.9 decision correction"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    seed = int(checkpoint.get("config", {}).get("experiment", {}).get("seed", 1111))
    seed_everything(seed)
    device = resolve_device(args.device)
    manifest = export_backbone_cache(
        checkpoint_path=args.checkpoint,
        data_path=args.data_path,
        output_dir=args.output_dir,
        device=device,
        num_workers=args.num_workers,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"Frozen cache: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
