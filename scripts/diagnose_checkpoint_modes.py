#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

from qfsd.data import build_dataloaders
from qfsd.losses import QFSDObjective
from qfsd.models import QFSDModel
from qfsd.training import evaluate_loader
from qfsd.training.checkpoint import load_checkpoint
from qfsd.utils import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate one QFSD checkpoint under MBSA/NGRF inference modes."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    device = resolve_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, map_location=device)
    base_config = copy.deepcopy(checkpoint["config"])
    base_config["data"]["path"] = args.data_path
    loaders, metadata = build_dataloaders(base_config)
    feature_dims = checkpoint.get("feature_dims", metadata["feature_dims"])

    rows: list[dict[str, object]] = []
    for mbsa_enabled in (True, False):
        for mode in ("content_trust", "content_only", "uniform"):
            config = copy.deepcopy(base_config)
            config["model"]["enable_mbsa"] = mbsa_enabled
            config["model"]["enable_ngrf"] = mode == "content_trust"
            config["model"]["fusion_weight_mode"] = mode

            model = QFSDModel(config, feature_dims).to(device)
            model.load_state_dict(checkpoint["model"], strict=True)
            objective = QFSDObjective(config).to(device)

            valid, _ = evaluate_loader(
                model, objective, loaders["valid"], device, calibration_active=True
            )
            test, _ = evaluate_loader(
                model, objective, loaders["test"], device, calibration_active=True
            )
            rows.append(
                {
                    "mbsa": mbsa_enabled,
                    "mode": mode,
                    "valid_MAE": float(valid["MAE"]),
                    "test_MAE": float(test["MAE"]),
                    "test_Corr": float(test["Corr"]),
                    "test_Acc7": float(test["Acc7"]),
                    "test_Acc2_posneg": float(test["Acc2_posneg"]),
                    "test_F1_posneg": float(test["F1_posneg"]),
                }
            )
            del model, objective
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    header = (
        f"{'MBSA':<6} {'mode':<14} {'vMAE':>8} {'tMAE':>8} {'Corr':>8} "
        f"{'Acc7%':>8} {'Acc2%':>8} {'F1%':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{str(row['mbsa']):<6} {str(row['mode']):<14} "
            f"{row['valid_MAE']:8.4f} {row['test_MAE']:8.4f} "
            f"{row['test_Corr']:8.4f} {100*row['test_Acc7']:8.2f} "
            f"{100*row['test_Acc2_posneg']:8.2f} {100*row['test_F1_posneg']:8.2f}"
        )

    output = Path(args.output) if args.output else Path(args.checkpoint).with_name(
        "inference_mode_diagnostic.json"
    )
    output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
