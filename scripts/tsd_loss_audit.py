#!/usr/bin/env python3
from __future__ import annotations

import argparse

import torch

from qfsd.config import load_config
from qfsd.data import build_dataloaders
from qfsd.losses.tsd_objective import TSDObjective
from qfsd.models.tsd_anchor import TSDAnchorModel
from qfsd.utils import resolve_device, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Print raw and weighted TSD loss scales")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-path")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1111)
    args = parser.parse_args()

    overrides = [f"experiment.seed={args.seed}"]
    if args.data_path:
        overrides.append(f"data.path={args.data_path}")
    config = load_config(args.config, overrides)
    seed_everything(args.seed)
    loaders, metadata = build_dataloaders(config)
    device = resolve_device(args.device)
    model = TSDAnchorModel(config, metadata["feature_dims"]).to(device)
    objective = TSDObjective(config).to(device)
    batch = next(iter(loaders["train"])).to(device)
    model.train()
    output = model(batch)
    losses = objective(output, batch)

    print("Raw losses")
    for key, value in losses.items():
        print(f"{key:12s}: {float(value.detach()):.8f}")
    print("\nWeighted structural contributions")
    for key in ("com", "pair", "pri", "orth", "sup"):
        raw = losses[key]
        weighted = objective.weights[key] * raw
        print(
            f"{key:12s}: lambda={objective.weights[key]:.6g} "
            f"raw={float(raw.detach()):.8f} weighted={float(weighted.detach()):.8f}"
        )

    model.zero_grad(set_to_none=True)
    losses["total"].backward()
    total_norm = torch.sqrt(
        sum(
            parameter.grad.detach().float().square().sum()
            for parameter in model.parameters()
            if parameter.grad is not None
        )
    )
    print(f"\nTotal gradient L2 norm: {float(total_norm):.8f}")


if __name__ == "__main__":
    main()
