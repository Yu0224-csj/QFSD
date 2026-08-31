#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from qfsd.evaluation.metrics import regression_metrics


def _show(name: str, prediction: np.ndarray, target: np.ndarray) -> None:
    m = regression_metrics(prediction, target)
    print(
        f"{name:24s} MAE={m['MAE']:.6f} Corr={m['Corr']:.6f} "
        f"Acc7={100*m['Acc7']:.3f} Acc2={100*m['Acc2_posneg']:.3f} "
        f"F1={100*m['F1_posneg']:.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions")
    args = parser.parse_args()
    path = Path(args.predictions)
    data = np.load(path, allow_pickle=True)
    target = np.asarray(data["target"]).reshape(-1)
    base = np.asarray(data["base_prediction"]).reshape(-1)
    anchor = np.asarray(data["anchor_prediction"]).reshape(-1)
    final = np.asarray(data["prediction"]).reshape(-1)
    correction = np.asarray(data["correction"]).reshape(-1)
    gates = np.asarray(data["gates"])
    weights = np.asarray(data["expert_blend_weights"])

    print("=" * 96)
    print("QFSD v0.9 frozen-backbone dual-decision report")
    print("EXPLICIT TEST-EXPOSED ORACLE ARTIFACT — NOT A CLEAN HOLDOUT RESULT")
    print("=" * 96)
    print(f"Predictions: {path}")
    print(f"Samples: {target.size}")
    print()
    _show("frozen_v07_base", base, target)
    _show("configured_anchor", anchor, target)
    _show("v09_final", final, target)

    base_error = np.abs(base - target)
    final_error = np.abs(final - target)
    improved = final_error < base_error - 1.0e-8
    worsened = final_error > base_error + 1.0e-8
    print("\nCorrection diagnostics")
    print("-" * 96)
    print(
        f"correction mean={correction.mean():.6f} std={correction.std():.6f} "
        f"min={correction.min():.6f} max={correction.max():.6f}"
    )
    print(
        f"improved samples={improved.sum()} ({100*improved.mean():.2f}%)  "
        f"worsened samples={worsened.sum()} ({100*worsened.mean():.2f}%)"
    )
    print(
        f"mean absolute-error gain={np.mean(base_error-final_error):.6f}  "
        f"mean regret={np.maximum(final_error-base_error, 0.0).mean():.6f}"
    )

    print("\nDecision gates: blend / ordinal / sign")
    print("-" * 96)
    for index, name in enumerate(("blend", "ordinal", "sign")):
        column = gates[:, index]
        print(
            f"{name:12s} mean={column.mean():.5f} std={column.std():.5f} "
            f"min={column.min():.5f} max={column.max():.5f}"
        )

    names = (
        "final_v07",
        "language",
        "audio_to_language",
        "vision_to_language",
        "global",
        "pair",
        "private",
        "fused",
    )
    print("\nLearned frozen-predictor blend weights")
    print("-" * 96)
    for index, name in enumerate(names):
        column = weights[:, index]
        print(
            f"{name:24s} mean={column.mean():.5f} std={column.std():.5f} "
            f"min={column.min():.5f} max={column.max():.5f}"
        )


if __name__ == "__main__":
    main()
