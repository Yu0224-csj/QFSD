#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from qfsd.evaluation.metrics import regression_metrics
from qfsd.models.cre import CRE_EXPERT_NAMES


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Report complementary-residual expert and utility-router diagnostics"
    )
    parser.add_argument("predictions", help="test_predictions.npz or valid_predictions.npz")
    args = parser.parse_args()

    path = Path(args.predictions)
    data = np.load(path, allow_pickle=True)
    required = {"expert_weights", "target"}
    missing = required - set(data.files)
    if missing:
        raise SystemExit(f"Missing {sorted(missing)} in {path}")

    target = np.asarray(data["target"], dtype=np.float64).reshape(-1, 1)
    weights = np.asarray(data["expert_weights"], dtype=np.float64)
    candidates = []
    print(f"Predictions: {path}")
    print("\nCandidate prediction metrics")
    print("-" * 92)
    print(f"{'candidate':22s} {'MAE':>9s} {'Corr':>9s} {'Acc7':>9s} {'Acc2':>9s} {'F1':>9s}")
    for name in CRE_EXPERT_NAMES:
        key = f"expert_prediction_{name}"
        if key not in data.files:
            raise SystemExit(f"Missing {key} in {path}")
        pred = np.asarray(data[key], dtype=np.float64).reshape(-1, 1)
        candidates.append(pred)
        metrics = regression_metrics(pred, target)
        print(
            f"{name:22s} {metrics['MAE']:9.4f} {metrics['Corr']:9.4f} "
            f"{100*metrics['Acc7']:9.2f} {100*metrics['Acc2_posneg']:9.2f} "
            f"{100*metrics['F1_posneg']:9.2f}"
        )

    stack = np.concatenate(candidates, axis=1)
    errors = np.abs(stack - target)
    best = errors.argmin(axis=1)
    router = weights.argmax(axis=1)
    selected_error = errors[np.arange(len(errors)), router]
    best_error = errors[np.arange(len(errors)), best]
    print("\nRouter utility")
    print("-" * 72)
    print(f"top-1 matches best candidate: {100*np.mean(router == best):.3f}%")
    print(f"mean selected error        : {selected_error.mean():.6f}")
    print(f"mean best-candidate error  : {best_error.mean():.6f}")
    print(f"mean utility regret        : {(selected_error-best_error).mean():.6f}")
    entropy = -(weights * np.log(np.clip(weights, 1.0e-12, None))).sum(axis=1)
    nonzero = (weights > 1.0e-8).sum(axis=1)
    print(f"router entropy             : {entropy.mean():.6f} ± {entropy.std():.6f}")
    print(f"active candidates          : {nonzero.mean():.3f} ± {nonzero.std():.3f}")

    print("\nRouting weights")
    print("-" * 72)
    for index, name in enumerate(CRE_EXPERT_NAMES):
        values = weights[:, index]
        print(
            f"{name:22s} mean={values.mean():.4f} std={values.std():.4f} "
            f"selected={100*np.mean(router == index):6.2f}%"
        )

    base_error = errors[:, 0]
    print("\nCandidate utility relative to language")
    print("-" * 72)
    for index, name in enumerate(CRE_EXPERT_NAMES[1:], start=1):
        gain = base_error - errors[:, index]
        print(
            f"{name:22s} improves={100*np.mean(gain>0):6.2f}% "
            f"mean_gain={gain.mean(): .6f} positive_gain={gain[gain>0].mean() if np.any(gain>0) else 0.0: .6f}"
        )

    print("\nAttractor gates")
    print("-" * 72)
    for key in (
        "attractor_gate_A_to_L",
        "attractor_gate_V_to_L",
        "attractor_gate_expert_blend",
    ):
        if key in data.files:
            values = np.asarray(data[key], dtype=np.float64).reshape(-1)
            print(
                f"{key:28s} mean={values.mean():.4f} std={values.std():.4f} "
                f"min={values.min():.4f} max={values.max():.4f}"
            )


if __name__ == "__main__":
    main()
