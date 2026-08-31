#!/usr/bin/env python3
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

from qfsd.data.synthetic import SyntheticMSADataset


def split_to_dict(dataset: SyntheticMSADataset) -> dict:
    text = np.stack([dataset.features["L"][i] for i in range(len(dataset))])
    audio = np.stack([dataset.features["A"][i] for i in range(len(dataset))])
    vision = np.stack([dataset.features["V"][i] for i in range(len(dataset))])
    return {
        "text": text,
        "audio": audio,
        "vision": vision,
        "regression_labels": dataset.labels,
        "id": [f"synthetic-{i}" for i in range(len(dataset))],
        "raw_text": ["synthetic sample"] * len(dataset),
        "audio_lengths": dataset.masks["A"].sum(axis=1),
        "vision_lengths": dataset.masks["V"].sum(axis=1),
        "text_lengths": dataset.masks["L"].sum(axis=1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="synthetic_mmsa.pkl")
    args = parser.parse_args()
    payload = {
        "train": split_to_dict(SyntheticMSADataset(96, seed=7)),
        "valid": split_to_dict(SyntheticMSADataset(32, seed=1007)),
        "test": split_to_dict(SyntheticMSADataset(32, seed=2007)),
    }
    with Path(args.output).open("wb") as handle:
        pickle.dump(payload, handle)
    print(args.output)


if __name__ == "__main__":
    main()
