#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def load_npz(path: str):
    return np.load(path, allow_pickle=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ridge probes on exported QFSD factors")
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", default="probe_results.json")
    parser.add_argument("--alpha", type=float, default=1.0)
    args = parser.parse_args()

    train = load_npz(args.train)
    test = load_npz(args.test)
    y_train = train["label"].reshape(-1)
    y_test = test["label"].reshape(-1)
    factor_keys = sorted(k for k in train.files if k.startswith("factor_") and k in test.files)
    results = {}
    for key in factor_keys:
        model = make_pipeline(StandardScaler(), Ridge(alpha=args.alpha))
        model.fit(train[key], y_train)
        pred = model.predict(test[key])
        results[key] = {"MAE": float(mean_absolute_error(y_test, pred))}
    Path(args.output).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
