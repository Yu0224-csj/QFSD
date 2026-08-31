#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from qfsd.data import build_dataloaders
from qfsd.evaluation.diagnostics import collect_outputs
from qfsd.models import QFSDModel
from qfsd.training.checkpoint import load_checkpoint
from qfsd.utils import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Export pooled QFSD factors for probes")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["train", "valid", "test"], default="test")
    parser.add_argument("--data-path")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output")
    args = parser.parse_args()

    device = resolve_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, map_location=device)
    config = checkpoint["config"]
    if args.data_path:
        config["data"]["path"] = args.data_path
    loaders, metadata = build_dataloaders(config)
    model = QFSDModel(config, checkpoint.get("feature_dims", metadata["feature_dims"])).to(device)
    model.load_state_dict(checkpoint["model"])
    arrays = collect_outputs(model, loaders[args.split], device)
    output = Path(args.output or Path(args.checkpoint).with_name(f"factors_{args.split}.npz"))
    np.savez_compressed(output, **arrays)
    print(output)


if __name__ == "__main__":
    main()
