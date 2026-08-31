#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from qfsd.config import load_config
from qfsd.evaluation.metrics import aggregate_seed_metrics
from qfsd.utils.serialization import write_json


def _child_env(seed: int) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = str(seed)
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("NUMEXPR_NUM_THREADS", "1")
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description="Run and aggregate multiple QFSD seeds")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-path")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1111, 1112, 1113, 1114, 1115])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-root")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    config_overrides = list(args.set)
    if args.data_path:
        config_overrides.append(f"data.path={args.data_path}")
    if args.validation_only:
        config_overrides.append("training.evaluate_test=false")
    config = load_config(args.config, config_overrides)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    root = Path(args.output_root or config["experiment"].get("output_root", "runs"))
    suffix = "valid" if args.validation_only else "test"
    group_dir = root / f"{config['experiment'].get('name', 'qfsd')}_{suffix}_seeds_{stamp}"
    group_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    rows: list[dict] = []
    manifest: list[dict] = []

    for seed in args.seeds:
        run_dir = group_dir / f"seed_{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            "-u",
            "scripts/train.py",
            "--config",
            args.config,
            "--seed",
            str(seed),
            "--device",
            args.device,
            "--output-dir",
            str(run_dir),
        ]
        if args.data_path:
            command.extend(["--data-path", args.data_path])
        for override in args.set:
            command.extend(["--set", override])
        if args.validation_only:
            command.extend(["--set", "training.evaluate_test=false"])

        with (run_dir / "console.log").open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
                env=_child_env(seed),
            )
        if completed.returncode != 0:
            raise RuntimeError(
                f"Seed {seed} failed with exit code {completed.returncode}. "
                f"See {run_dir / 'console.log'}"
            )

        summary = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        source = summary["valid"] if args.validation_only else summary["test"]
        record = dict(source)
        record["seed"] = seed
        rows.append(record)
        records.append(source)
        manifest.append(
            {
                "seed": seed,
                "run_dir": str(run_dir.resolve()),
                "command": command,
                "returncode": completed.returncode,
            }
        )
        print(
            f"seed={seed} MAE={source['MAE']:.6f} Corr={source.get('Corr', float('nan')):.6f} "
            f"Acc7={100*source.get('Acc7', 0.0):.3f}"
        )

    aggregate = aggregate_seed_metrics(records)
    pd.DataFrame(rows).to_csv(group_dir / f"seed_{suffix}_metrics.csv", index=False)
    write_json(aggregate, group_dir / f"aggregate_{suffix}.json")
    write_json(manifest, group_dir / "run_manifest.json")
    print(f"Saved multi-seed results to {group_dir}")
    print(aggregate)


if __name__ == "__main__":
    main()
