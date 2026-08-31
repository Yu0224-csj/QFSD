#!/usr/bin/env python3
from __future__ import annotations

import tempfile
from pathlib import Path

from qfsd.config import load_config
from qfsd.data import build_dataloaders
from qfsd.training.tsd_engine import train_tsd_experiment
from qfsd.utils import resolve_device, seed_everything


def main() -> None:
    config = load_config("configs/tsd_anchor/synthetic.yaml")
    seed_everything(int(config["experiment"].get("seed", 1111)))
    loaders, metadata = build_dataloaders(config)
    device = resolve_device(config["experiment"].get("device", "cpu"))
    with tempfile.TemporaryDirectory(prefix="tsd_anchor_smoke_") as tmp:
        summary = train_tsd_experiment(
            config,
            loaders,
            metadata["feature_dims"],
            Path(tmp),
            device,
        )
        assert summary["best_epoch"] >= 1
        assert summary["test"]
        print("TSD anchor smoke test passed")
        print(summary["test"])


if __name__ == "__main__":
    main()
