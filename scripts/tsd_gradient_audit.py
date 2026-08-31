#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Any

import torch

from qfsd.config import load_config
from qfsd.data import build_dataloaders
from qfsd.losses.tsd_objective import TSDObjective
from qfsd.models.tsd_anchor import TSDAnchorModel
from qfsd.utils import resolve_device, seed_everything

TERMS = ("task", "com", "pair", "pri", "orth", "sup")


def parameter_group(name: str) -> str:
    if name.startswith((
        "text_encoder.",
        "audio_encoder.",
        "vision_encoder.",
        "modality_projections.",
    )):
        return "encoders"
    if name.startswith("factorizer.common_encoder."):
        return "common"
    if name.startswith("factorizer.pair_encoders."):
        return "pair"
    if name.startswith("factorizer.private_encoders."):
        return "private"
    if name.startswith("supervisor."):
        return "supervisor"
    if name.startswith("saca."):
        return "saca"
    if name.startswith("predictor."):
        return "predictor"
    return "other"


def collect_gradient_norms(model: torch.nn.Module) -> dict[str, float]:
    squares: dict[str, torch.Tensor] = defaultdict(lambda: torch.zeros((), device=next(model.parameters()).device))
    count = 0
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        grad = parameter.grad.detach().float()
        value = grad.square().sum()
        squares[parameter_group(name)] = squares[parameter_group(name)] + value
        squares["all"] = squares["all"] + value
        count += 1
    result = {key: float(torch.sqrt(value).cpu()) for key, value in squares.items()}
    result["gradient_tensors"] = float(count)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit raw/weighted TSD loss gradients")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-path")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--batches", type=int, default=3)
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
    model.train()

    value_sums: dict[str, float] = defaultdict(float)
    norm_sums: dict[str, dict[str, float]] = {
        term: defaultdict(float) for term in TERMS
    }
    seen = 0

    for batch_index, batch in enumerate(loaders["train"]):
        if batch_index >= args.batches:
            break
        batch = batch.to(device)
        output = model(batch)
        losses = objective(output, batch)
        weighted = {
            "task": losses["task"],
            "com": objective.weights["com"] * losses["com"],
            "pair": objective.weights["pair"] * losses["pair"],
            "pri": objective.weights["pri"] * losses["pri"],
            "orth": objective.weights["orth"] * losses["orth"],
            "sup": objective.weights["sup"] * losses["sup"],
        }

        for term_index, term in enumerate(TERMS):
            model.zero_grad(set_to_none=True)
            weighted[term].backward(retain_graph=term_index < len(TERMS) - 1)
            norms = collect_gradient_norms(model)
            value_sums[term] += float(weighted[term].detach().cpu())
            for group, value in norms.items():
                norm_sums[term][group] += value
        seen += 1
        del output, losses, weighted, batch
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if seen == 0:
        raise RuntimeError("No training batches were audited")

    groups = ["all", "encoders", "common", "pair", "private", "supervisor", "saca", "predictor", "other"]
    print(f"Audited batches: {seen}")
    print("\nMean weighted loss values")
    for term in TERMS:
        print(f"{term:10s}: {value_sums[term] / seen:.10f}")

    print("\nMean gradient L2 norms by parameter group")
    header = f"{'term':10s}" + "".join(f"{group:>13s}" for group in groups)
    print(header)
    print("-" * len(header))
    for term in TERMS:
        row = f"{term:10s}"
        for group in groups:
            row += f"{norm_sums[term].get(group, 0.0) / seen:13.6g}"
        print(row)

    task_norm = norm_sums["task"].get("all", 0.0) / seen
    print("\nGlobal weighted-gradient ratio relative to task")
    for term in TERMS:
        norm = norm_sums[term].get("all", 0.0) / seen
        ratio = norm / max(task_norm, 1.0e-30)
        print(f"{term:10s}: norm={norm:.8g} ratio_to_task={ratio:.8g}")

    structural_sq = 0.0
    for term in TERMS[1:]:
        n = norm_sums[term].get("all", 0.0) / seen
        structural_sq += n * n
    print(f"\nRSS structural/task gradient ratio: {(structural_sq ** 0.5) / max(task_norm, 1.0e-30):.8g}")


if __name__ == "__main__":
    main()
