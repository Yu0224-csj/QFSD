#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from qfsd.frozen_decision import (
    load_frozen_decision_config,
    train_frozen_decision_experiment,
)
from qfsd.utils import resolve_device, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a frozen-backbone dual-decision correction head"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    overrides = list(args.set)
    if args.seed is not None:
        overrides.append(f"experiment.seed={args.seed}")
    config = load_frozen_decision_config(args.config, overrides)
    seed = int(config["experiment"].get("seed", 1111))
    seed_everything(seed)
    device = resolve_device(args.device)

    if args.output_dir:
        run_dir = Path(args.output_dir)
    else:
        root = Path(config["experiment"].get("output_root", "runs"))
        name = str(config["experiment"].get("name", "qfsd_v09_fbdc"))
        run_dir = root / name / datetime.now().strftime("%Y%m%d-%H%M%S")

    summary = train_frozen_decision_experiment(
        config=config,
        cache_dir=args.cache_dir,
        run_dir=run_dir,
        device=device,
    )
    print(f"Run directory: {run_dir}")
    print(summary["test"])


if __name__ == "__main__":
    main()
