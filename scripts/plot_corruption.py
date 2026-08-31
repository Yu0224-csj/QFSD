#!/usr/bin/env python3
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--output", default="corruption_plot.pdf")
    args = parser.parse_args()
    data = pd.read_csv(args.csv)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for modality, frame in data.groupby("modality"):
        axes[0].plot(frame["level"], frame["trust_mean"], marker="o", label=modality)
        axes[1].plot(frame["level"], frame["MAE"], marker="o", label=modality)
    axes[0].set_title("Nuisance-derived trust")
    axes[0].set_xlabel("Corruption level")
    axes[0].set_ylabel("Mean trust")
    axes[1].set_title("Prediction error")
    axes[1].set_xlabel("Corruption level")
    axes[1].set_ylabel("MAE")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.output, bbox_inches="tight")
    print(args.output)


if __name__ == "__main__":
    main()
