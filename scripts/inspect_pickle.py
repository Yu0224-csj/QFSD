#!/usr/bin/env python3
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np


def describe(value):
    if isinstance(value, np.ndarray):
        return f"ndarray shape={value.shape} dtype={value.dtype}"
    if isinstance(value, (list, tuple)):
        return f"{type(value).__name__} len={len(value)}"
    return type(value).__name__


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect an MMSA-style pickle")
    parser.add_argument("path")
    args = parser.parse_args()
    with Path(args.path).open("rb") as handle:
        payload = pickle.load(handle)
    for split, data in payload.items():
        print(f"[{split}]")
        if isinstance(data, dict):
            for key, value in data.items():
                print(f"  {key}: {describe(value)}")
        else:
            print(f"  {describe(data)}")


if __name__ == "__main__":
    main()
