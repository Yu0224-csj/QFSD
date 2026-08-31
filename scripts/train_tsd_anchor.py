#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from qfsd.config import load_config
from qfsd.data import build_dataloaders
from qfsd.training.tsd_engine import train_tsd_experiment
from qfsd.utils import resolve_device, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the clean-room TSD anchor")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-path")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--output-dir")
    parser.add_argument("--set", action="append", default=[], help="Override key=value")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = list(args.set)
    if args.data_path:
        overrides.append(f"data.path={args.data_path}")
    if args.seed is not None:
        overrides.append(f"experiment.seed={args.seed}")
    if args.device:
        overrides.append(f"experiment.device={args.device}")
    config = load_config(args.config, overrides)
    seed = int(config["experiment"].get("seed", 1111))
    seed_everything(seed)
    loaders, metadata = build_dataloaders(config)
    device = resolve_device(config["experiment"].get("device", "auto"))

    if args.output_dir:
        run_dir = Path(args.output_dir)
    else:
        root = Path(config["experiment"].get("output_root", "runs"))
        name = config["experiment"].get("name", "tsd_anchor")
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = root / name / f"seed_{seed}_{stamp}"
    summary = train_tsd_experiment(config, loaders, metadata["feature_dims"], run_dir, device)
    print(f"Run directory: {run_dir}")
    print(summary["test"])


if __name__ == "__main__":
    main()
