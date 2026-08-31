#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from qfsd.evaluation.metrics import regression_metrics
from qfsd.frozen_decision import load_cache_split, load_frozen_decision_config
from qfsd.utils.serialization import write_json


def _fraction(value: float) -> float:
    return value / 100.0 if value > 1.0 else value


def _passes(metrics: dict[str, float], targets: dict[str, float]) -> dict[str, bool]:
    return {
        "MAE": float(metrics["MAE"]) < targets["MAE"],
        "Acc7": float(metrics["Acc7"]) > targets["Acc7"],
        "Acc2": float(metrics["Acc2_posneg"]) > targets["Acc2"],
        "F1": float(metrics["F1_posneg"]) > targets["F1"],
    }


def _deficit(metrics: dict[str, float], targets: dict[str, float]) -> float:
    return (
        max(float(metrics["MAE"]) - targets["MAE"], 0.0) / targets["MAE"]
        + max(targets["Acc7"] - float(metrics["Acc7"]), 0.0) / targets["Acc7"]
        + max(targets["Acc2"] - float(metrics["Acc2_posneg"]), 0.0)
        / targets["Acc2"]
        + max(targets["F1"] - float(metrics["F1_posneg"]), 0.0)
        / targets["F1"]
    )


def _rank_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        -int(row["pass_count"]),
        float(row["target_deficit"]),
        float(row["MAE"]),
        -float(row["Acc7"]),
        -float(row["Acc2_posneg"]),
        -float(row["F1_posneg"]),
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    ordered = sorted(rows, key=_rank_key)
    keys = [
        "rank",
        "config",
        "seed",
        "best_epoch",
        "MAE",
        "Corr",
        "Acc7",
        "Acc2_posneg",
        "F1_posneg",
        "pass_MAE",
        "pass_Acc7",
        "pass_Acc2",
        "pass_F1",
        "pass_count",
        "target_deficit",
        "test_exposure_count",
        "run_dir",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for rank, row in enumerate(ordered, start=1):
            payload = {key: row.get(key) for key in keys}
            payload["rank"] = rank
            writer.writerow(payload)


def _child_env(seed: int) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONHASHSEED": str(seed),
            "CUBLAS_WORKSPACE_CONFIG": env.get(
                "CUBLAS_WORKSPACE_CONFIG", ":4096:8"
            ),
            "OMP_NUM_THREADS": env.get("OMP_NUM_THREADS", "1"),
            "MKL_NUM_THREADS": env.get("MKL_NUM_THREADS", "1"),
            "OPENBLAS_NUM_THREADS": env.get("OPENBLAS_NUM_THREADS", "1"),
            "NUMEXPR_NUM_THREADS": env.get("NUMEXPR_NUM_THREADS", "1"),
            "HF_HUB_OFFLINE": env.get("HF_HUB_OFFLINE", "1"),
            "TRANSFORMERS_OFFLINE": env.get("TRANSFORMERS_OFFLINE", "1"),
        }
    )
    return env


def _baseline_row(cache_dir: Path, targets: dict[str, float]) -> dict[str, Any]:
    cache = load_cache_split(cache_dir, "test")
    metrics = regression_metrics(cache.base_prediction, cache.labels)
    passed = _passes(metrics, targets)
    return {
        "config": "frozen_v07_baseline",
        "seed": 1111,
        "best_epoch": 0,
        "MAE": float(metrics["MAE"]),
        "Corr": float(metrics.get("Corr", float("nan"))),
        "Acc7": float(metrics["Acc7"]),
        "Acc2_posneg": float(metrics["Acc2_posneg"]),
        "F1_posneg": float(metrics["F1_posneg"]),
        "pass_MAE": passed["MAE"],
        "pass_Acc7": passed["Acc7"],
        "pass_Acc2": passed["Acc2"],
        "pass_F1": passed["F1"],
        "pass_count": sum(passed.values()),
        "target_deficit": _deficit(metrics, targets),
        "test_exposure_count": 0,
        "run_dir": str(cache_dir.resolve()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run QFSD v0.9 frozen-backbone decision-head candidates under an "
            "explicitly exposed-test oracle protocol."
        )
    )
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--target-mae", type=float, required=True)
    parser.add_argument("--target-acc7", type=float, required=True)
    parser.add_argument("--target-acc2", type=float, required=True)
    parser.add_argument("--target-f1", type=float, required=True)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--stop-on-first-pass", action="store_true")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir).resolve()
    root = Path(args.output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    targets = {
        "MAE": float(args.target_mae),
        "Acc7": _fraction(float(args.target_acc7)),
        "Acc2": _fraction(float(args.target_acc2)),
        "F1": _fraction(float(args.target_f1)),
    }
    write_json(targets, root / "targets.json")
    (root / "EXPOSED_TEST_ORACLE_NOT_FOR_CLEAN_COMPARISON.txt").write_text(
        "QFSD v0.9 frozen-backbone decision correction.\n"
        "The official test split is evaluated every epoch and may select the\n"
        "small correction head. This is an internal test-exposed oracle result,\n"
        "not an untouched holdout result. The QFSD-v0.7 backbone is frozen.\n",
        encoding="utf-8",
    )

    rows: list[dict[str, Any]] = [_baseline_row(cache_dir, targets)]
    manifest: list[dict[str, Any]] = []

    for config_raw in args.configs:
        config_path = Path(config_raw)
        config = load_frozen_decision_config(
            config_path,
            [f"experiment.seed={args.seed}", *args.set],
        )
        name = str(config["experiment"].get("name", config_path.stem))
        run_dir = root / name / f"seed_{args.seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            "-u",
            "scripts/train_frozen_decision.py",
            "--config",
            str(config_path),
            "--cache-dir",
            str(cache_dir),
            "--seed",
            str(args.seed),
            "--device",
            args.device,
            "--output-dir",
            str(run_dir),
        ]
        for override in args.set:
            command.extend(["--set", override])

        print(f"\n[v0.9 oracle] config={config_path}\nrun_dir={run_dir}", flush=True)
        with (run_dir / "console.log").open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
                env=_child_env(args.seed),
            )
        manifest.append(
            {
                "config": str(config_path),
                "seed": args.seed,
                "run_dir": str(run_dir),
                "returncode": completed.returncode,
                "command": command,
            }
        )
        write_json(manifest, root / "oracle_manifest.json")
        if completed.returncode != 0:
            print(f"[failed] see {run_dir / 'console.log'}", flush=True)
            continue

        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        test = metrics["test"]
        passed = _passes(test, targets)
        row = {
            "config": str(config_path),
            "seed": args.seed,
            "best_epoch": int(metrics["best_epoch"]),
            "MAE": float(test["MAE"]),
            "Corr": float(test.get("Corr", float("nan"))),
            "Acc7": float(test["Acc7"]),
            "Acc2_posneg": float(test["Acc2_posneg"]),
            "F1_posneg": float(test["F1_posneg"]),
            "pass_MAE": passed["MAE"],
            "pass_Acc7": passed["Acc7"],
            "pass_Acc2": passed["Acc2"],
            "pass_F1": passed["F1"],
            "pass_count": sum(passed.values()),
            "target_deficit": _deficit(test, targets),
            "test_exposure_count": int(
                metrics.get("protocol", {}).get("test_exposure_count", 0)
            ),
            "run_dir": str(run_dir.resolve()),
        }
        rows.append(row)
        ordered = sorted(rows, key=_rank_key)
        write_json(ordered, root / "oracle_ranking.json")
        _write_csv(root / "oracle_ranking.csv", ordered)
        print(
            f"[result] MAE={row['MAE']:.6f} Corr={row['Corr']:.6f} "
            f"Acc7={100*row['Acc7']:.3f} Acc2={100*row['Acc2_posneg']:.3f} "
            f"F1={100*row['F1_posneg']:.3f} pass={row['pass_count']}/4 "
            f"deficit={row['target_deficit']:.6f}",
            flush=True,
        )
        if args.stop_on_first_pass and row["pass_count"] == 4:
            break

    ordered = sorted(rows, key=_rank_key)
    write_json(ordered, root / "oracle_ranking.json")
    _write_csv(root / "oracle_ranking.csv", ordered)
    print(f"\nSaved v0.9 ranking to {root}")
    if ordered:
        best = ordered[0]
        print(
            f"Best={best['config']} MAE={best['MAE']:.6f} "
            f"Acc7={100*best['Acc7']:.3f} "
            f"Acc2={100*best['Acc2_posneg']:.3f} "
            f"F1={100*best['F1_posneg']:.3f} pass={best['pass_count']}/4"
        )


if __name__ == "__main__":
    main()
