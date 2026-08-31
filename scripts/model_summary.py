#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from qfsd.config import load_config
from qfsd.data import build_dataloaders
from qfsd.models import QFSDModel


def count_parameters(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return total, trainable


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/synthetic.yaml")
    parser.add_argument("--data-path")
    args = parser.parse_args()
    overrides = []
    if args.data_path:
        overrides.append(f"data.path={args.data_path}")
    config = load_config(Path(args.config), overrides)
    _, metadata = build_dataloaders(config)
    model = QFSDModel(config, metadata["feature_dims"])
    total, trainable = count_parameters(model)
    print(model)
    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}")


if __name__ == "__main__":
    main()
