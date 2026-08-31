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


DEFAULT_CONFIGS = [
    "configs/tsd_anchor/mosi_paper128_mse.yaml",
    "configs/tsd_anchor/mosi_paper256_mse.yaml",
    "configs/tsd_anchor/mosi_stable256_mse.yaml",
    "configs/tsd_anchor/mosi_emoe256_mse.yaml",
    "configs/tsd_anchor/mosi_emoe256_l1.yaml",
]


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
    parser = argparse.ArgumentParser(description="Validation-only TSD anchor screening")
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--output-root")
    parser.add_argument("--configs", nargs="*", default=DEFAULT_CONFIGS)
    parser.add_argument("--keep-checkpoints", action="store_true")
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    root = Path(args.output_root or "/root/shared-nvme/qfsd/runs")
    group = root / f"tsd_anchor_screen_{stamp}"
    group.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    for config_path in args.configs:
        config_name = Path(config_path).stem
        run_dir = group / config_name / f"seed_{args.seed}"
        run_dir.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            "-u",
            "scripts/train_tsd_anchor.py",
            "--config",
            config_path,
            "--data-path",
            args.data_path,
            "--seed",
            str(args.seed),
            "--device",
            args.device,
            "--output-dir",
            str(run_dir),
            "--set",
            "training.evaluate_test=false",
        ]
        print(f"\n=== {config_name} ===")
        print(" ".join(command))
        with (run_dir / "console.log").open("w", encoding="utf-8") as log:
            completed = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
                env=_child_env(args.seed),
            )
        if completed.returncode != 0:
            raise RuntimeError(
                f"Candidate {config_name} failed. See {run_dir / 'console.log'}"
            )
        summary = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        valid = summary["valid"]
        row = {
            "candidate": config_name,
            "config": config_path,
            "seed": args.seed,
            "best_epoch": summary["best_epoch"],
            "MAE": valid["MAE"],
            "Corr": valid["Corr"],
            "Acc7": valid["Acc7"],
            "Acc2": valid["Acc2_posneg"],
            "F1": valid["F1_posneg"],
            "run_dir": str(run_dir),
        }
        rows.append(row)
        print(row)

        if not args.keep_checkpoints:
            for name in ("best.pt", "valid_predictions.npz", "test_predictions.npz"):
                path = run_dir / name
                if path.exists():
                    path.unlink()

    rows.sort(key=lambda item: float(item["MAE"]))
    csv_path = group / "ranking.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (group / "ranking.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nSaved TSD anchor screening to {group}")
    for row in rows:
        print(
            f"{row['candidate']:28s} MAE={float(row['MAE']):.4f} "
            f"Corr={float(row['Corr']):.4f} Acc7={100*float(row['Acc7']):.2f} "
            f"Acc2={100*float(row['Acc2']):.2f} F1={100*float(row['F1']):.2f}"
        )


if __name__ == "__main__":
    main()
