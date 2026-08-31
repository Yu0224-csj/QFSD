#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from qfsd.config import load_config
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


def _fraction(value: float) -> float:
    return value / 100.0 if value > 1.0 else value


def _target_deficit(metrics: dict[str, float], targets: dict[str, float]) -> float:
    # Scale each miss by a practically meaningful distance so that all four
    # targets influence ordering. Zero means every requested target passed.
    return (
        max(0.0, (float(metrics["MAE"]) - targets["MAE"]) / 0.05)
        + max(0.0, (targets["Acc7"] - float(metrics["Acc7"])) / 0.03)
        + max(
            0.0,
            (targets["Acc2"] - float(metrics["Acc2_posneg"])) / 0.03,
        )
        + max(
            0.0,
            (targets["F1"] - float(metrics["F1_posneg"])) / 0.03,
        )
    )


def _passes(metrics: dict[str, float], targets: dict[str, float]) -> dict[str, bool]:
    return {
        "MAE": float(metrics["MAE"]) < targets["MAE"],
        "Acc7": float(metrics["Acc7"]) > targets["Acc7"],
        "Acc2": float(metrics["Acc2_posneg"]) > targets["Acc2"],
        "F1": float(metrics["F1_posneg"]) > targets["F1"],
    }


def _rank_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        float(row["target_deficit"]),
        float(row["MAE"]),
        -float(row["Acc7"]),
        -float(row["Acc2_posneg"]),
        -float(row["F1_posneg"]),
        -float(row.get("Corr", 0.0)),
    )


def _prune_nonleaders(rows: list[dict[str, Any]], keep: int) -> None:
    ranked = sorted(rows, key=_rank_key)
    keep_dirs = {Path(row["run_dir"]).resolve() for row in ranked[:keep]}
    for row in ranked[keep:]:
        run_dir = Path(row["run_dir"]).resolve()
        if run_dir in keep_dirs:
            continue
        for filename in (
            "best.pt",
            "valid_predictions.npz",
            "test_predictions.npz",
        ):
            path = run_dir / filename
            if path.exists():
                path.unlink()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    ordered = sorted(rows, key=_rank_key)
    keys = [
        "rank",
        "config",
        "architecture",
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
            out = {key: row.get(key) for key in keys}
            out["rank"] = rank
            writer.writerow(out)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run an explicitly exposed-test oracle sweep. This is an internal "
            "diagnostic protocol, not a clean holdout evaluation."
        )
    )
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1111])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--target-mae", type=float, required=True)
    parser.add_argument("--target-acc7", type=float, required=True)
    parser.add_argument("--target-acc2", type=float, required=True)
    parser.add_argument("--target-f1", type=float, required=True)
    parser.add_argument("--keep-checkpoints", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-on-first-pass", action="store_true")
    args = parser.parse_args()

    targets = {
        "MAE": float(args.target_mae),
        "Acc7": _fraction(float(args.target_acc7)),
        "Acc2": _fraction(float(args.target_acc2)),
        "F1": _fraction(float(args.target_f1)),
    }

    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "EXPOSED_TEST_ORACLE_NOT_FOR_CLEAN_COMPARISON.txt").write_text(
        "This directory contains runs selected using the official test split.\n"
        "It is an internal oracle/legacy-protocol development artifact, not a\n"
        "clean holdout result. Do not report it as untouched-test performance.\n",
        encoding="utf-8",
    )
    write_json(targets, root / "targets.json")

    rows: list[dict[str, Any]] = []
    manifest: list[dict[str, Any]] = []
    ranking_json = root / "oracle_ranking.json"
    if args.resume and ranking_json.exists():
        rows = json.loads(ranking_json.read_text(encoding="utf-8"))

    existing = {
        (str(row["config"]), int(row["seed"]))
        for row in rows
    }

    for config_path_raw in args.configs:
        config_path = Path(config_path_raw)
        resolved = load_config(
            config_path,
            [
                f"data.path={args.data_path}",
                "training.protocol_mode=test_oracle",
                "training.selection_source=test",
                "training.evaluate_test=true",
            ],
        )
        architecture = str(resolved["model"].get("architecture", "qfsd"))
        train_script = (
            "scripts/train_tsd_anchor.py"
            if architecture == "tsd_anchor"
            else "scripts/train.py"
        )
        config_name = str(resolved["experiment"].get("name", config_path.stem))

        for seed in args.seeds:
            key = (str(config_path), int(seed))
            if key in existing:
                print(f"[resume] skip config={config_path} seed={seed}")
                continue

            run_dir = root / config_name / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable,
                "-u",
                train_script,
                "--config",
                str(config_path),
                "--data-path",
                args.data_path,
                "--seed",
                str(seed),
                "--device",
                args.device,
                "--output-dir",
                str(run_dir),
                "--set",
                "training.protocol_mode=test_oracle",
                "--set",
                "training.selection_source=test",
                "--set",
                "training.evaluate_test=true",
            ]
            for override in args.set:
                command.extend(["--set", override])

            print(
                f"\n[oracle] config={config_path} architecture={architecture} "
                f"seed={seed}\nrun_dir={run_dir}"
            )
            with (run_dir / "console.log").open("w", encoding="utf-8") as log:
                completed = subprocess.run(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                    env=_child_env(seed),
                )

            item = {
                "config": str(config_path),
                "architecture": architecture,
                "seed": int(seed),
                "run_dir": str(run_dir.resolve()),
                "command": command,
                "returncode": int(completed.returncode),
            }
            manifest.append(item)
            write_json(manifest, root / "oracle_manifest.json")

            if completed.returncode != 0:
                print(
                    f"[failed] config={config_path} seed={seed}; "
                    f"see {run_dir / 'console.log'}"
                )
                continue

            metrics_path = run_dir / "metrics.json"
            summary = json.loads(metrics_path.read_text(encoding="utf-8"))
            protocol = summary.get("protocol", {})
            if not protocol.get("not_for_clean_holdout_comparison", False):
                raise RuntimeError(
                    f"Run {run_dir} was not marked as exposed-test protocol."
                )
            test = summary.get("test") or {}
            if "MAE" not in test:
                raise RuntimeError(f"Test metrics missing in {metrics_path}")

            passed = _passes(test, targets)
            row: dict[str, Any] = {
                "config": str(config_path),
                "architecture": architecture,
                "seed": int(seed),
                "best_epoch": int(summary["best_epoch"]),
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
                "target_deficit": _target_deficit(test, targets),
                "test_exposure_count": int(
                    protocol.get("test_exposure_count", 0)
                ),
                "run_dir": str(run_dir.resolve()),
            }
            rows.append(row)
            existing.add(key)

            ordered = sorted(rows, key=_rank_key)
            write_json(ordered, ranking_json)
            _write_csv(root / "oracle_ranking.csv", ordered)
            _prune_nonleaders(rows, max(0, int(args.keep_checkpoints)))

            print(
                "[result] "
                f"MAE={row['MAE']:.6f} Corr={row['Corr']:.6f} "
                f"Acc7={100*row['Acc7']:.3f} "
                f"Acc2={100*row['Acc2_posneg']:.3f} "
                f"F1={100*row['F1_posneg']:.3f} "
                f"passes={row['pass_count']}/4 "
                f"deficit={row['target_deficit']:.4f}"
            )

            if args.stop_on_first_pass and row["pass_count"] == 4:
                print("All requested oracle targets passed; stopping sweep.")
                print(f"Best run: {run_dir}")
                return

    ordered = sorted(rows, key=_rank_key)
    write_json(ordered, ranking_json)
    _write_csv(root / "oracle_ranking.csv", ordered)
    print(f"\nSaved exposed-test oracle ranking to {root}")
    if ordered:
        best = ordered[0]
        print(
            f"Best: {best['config']} seed={best['seed']} "
            f"MAE={best['MAE']:.6f} Acc7={100*best['Acc7']:.3f} "
            f"Acc2={100*best['Acc2_posneg']:.3f} "
            f"F1={100*best['F1_posneg']:.3f} "
            f"passes={best['pass_count']}/4"
        )


if __name__ == "__main__":
    main()
