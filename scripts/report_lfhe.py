#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from qfsd.evaluation.metrics import regression_metrics
from qfsd.models.lfhe import EXPERT_NAMES


def main() -> None:
    parser = argparse.ArgumentParser(description="Report LFHE expert/router diagnostics")
    parser.add_argument("predictions", help="test_predictions.npz or valid_predictions.npz")
    args = parser.parse_args()

    path = Path(args.predictions)
    data = np.load(path, allow_pickle=True)
    if "expert_weights" not in data.files:
        raise SystemExit(f"No LFHE expert_weights in {path}")

    weights = np.asarray(data["expert_weights"], dtype=np.float64)
    target = np.asarray(data["target"], dtype=np.float64).reshape(-1, 1)
    print(f"Predictions: {path}")
    print("\nExpert weights")
    print("-" * 72)
    for index, name in enumerate(EXPERT_NAMES):
        values = weights[:, index]
        print(
            f"{name:10s} mean={values.mean():.4f} std={values.std():.4f} "
            f"min={values.min():.4f} max={values.max():.4f}"
        )
    entropy = -(weights * np.log(np.clip(weights, 1.0e-12, None))).sum(axis=1)
    print(f"router entropy mean={entropy.mean():.4f} std={entropy.std():.4f}")

    print("\nExpert prediction metrics")
    print("-" * 88)
    print(f"{'expert':10s} {'MAE':>9s} {'Corr':>9s} {'Acc7':>9s} {'Acc2':>9s} {'F1':>9s}")
    for name in EXPERT_NAMES:
        key = f"expert_prediction_{name}"
        if key not in data.files:
            continue
        metrics = regression_metrics(np.asarray(data[key]), target)
        print(
            f"{name:10s} {metrics['MAE']:9.4f} {metrics['Corr']:9.4f} "
            f"{100*metrics['Acc7']:9.2f} {100*metrics['Acc2_posneg']:9.2f} "
            f"{100*metrics['F1_posneg']:9.2f}"
        )

    print("\nAttractor gates")
    print("-" * 72)
    for key in ("attractor_gate_A_to_L", "attractor_gate_V_to_L", "attractor_gate_expert_blend"):
        if key in data.files:
            values = np.asarray(data[key], dtype=np.float64).reshape(-1)
            print(
                f"{key:24s} mean={values.mean():.4f} std={values.std():.4f} "
                f"min={values.min():.4f} max={values.max():.4f}"
            )


if __name__ == "__main__":
    main()
