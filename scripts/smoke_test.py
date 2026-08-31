#!/usr/bin/env python3
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch

from qfsd.config import load_config
from qfsd.data import build_dataloaders
from qfsd.losses import QFSDObjective
from qfsd.models import QFSDModel
from qfsd.training import train_experiment
from qfsd.utils import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    parser.add_argument(
        "--config",
        default=None,
        help="Optional config path; defaults to configs/synthetic.yaml",
    )
    args = parser.parse_args()
    config_path = (
        Path(args.config)
        if args.config is not None
        else Path(__file__).resolve().parents[1] / "configs" / "synthetic.yaml"
    )
    overrides = ["training.epochs=1"] if args.fast else []
    config = load_config(config_path, overrides)
    seed_everything(int(config["experiment"]["seed"]))
    loaders, metadata = build_dataloaders(config)
    batch = next(iter(loaders["train"]))
    model = QFSDModel(config, metadata["feature_dims"])
    objective = QFSDObjective(config)
    output = model(batch, calibration_active=True)
    losses = objective(output, batch)
    losses["total"].backward()
    assert output.prediction.shape == batch.labels.shape
    assert torch.isfinite(losses["total"])
    with tempfile.TemporaryDirectory(prefix="qfsd_smoke_") as tmp:
        train_experiment(config, loaders, metadata["feature_dims"], tmp, torch.device("cpu"))
    print("QFSD smoke test passed")


if __name__ == "__main__":
    main()
