#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from qfsd.data import build_dataloaders
from qfsd.losses import QFSDObjective
from qfsd.models import QFSDModel
from qfsd.training import evaluate_loader
from qfsd.training.checkpoint import load_checkpoint
from qfsd.utils import resolve_device
from qfsd.utils.serialization import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a QFSD checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["train", "valid", "test"], default="test")
    parser.add_argument("--data-path")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output")
    args = parser.parse_args()

    device = resolve_device(args.device)
    ckpt = load_checkpoint(args.checkpoint, map_location=device)
    config = ckpt["config"]
    if args.data_path:
        config["data"]["path"] = args.data_path
    loaders, metadata = build_dataloaders(config)
    feature_dims = ckpt.get("feature_dims", metadata["feature_dims"])
    model = QFSDModel(config, feature_dims).to(device)
    model.load_state_dict(ckpt["model"])
    objective = QFSDObjective(config).to(device)
    metrics, arrays = evaluate_loader(model, objective, loaders[args.split], device, True)
    print(metrics)

    output = Path(args.output) if args.output else Path(args.checkpoint).with_name(f"{args.split}_eval")
    write_json(metrics, output.with_suffix(".json"))
    np.savez_compressed(output.with_suffix(".npz"), **arrays)


if __name__ == "__main__":
    main()
