#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path


DEFAULT_CANDIDATES = [
    "configs/v03/mosi_core_l1.yaml",
    "configs/v03/mosi_current_anchor.yaml",
    "configs/v03/mosi_regularized.yaml",
    "configs/v03/mosi_multitask.yaml",
    "configs/v03/mosi_anchor.yaml",
    "configs/v03/mosi_anchor_mbsa.yaml",
    "configs/v03/mosi_full_clean.yaml",
    "configs/v03/mosi_full.yaml",
    "configs/v03/mosi_wide_anchor.yaml",
    "configs/v03/mosi_dlf_like_anchor.yaml",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validation-only screening for QFSD v0.3 candidates"
    )
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1111])
    parser.add_argument("--candidates", nargs="+", default=DEFAULT_CANDIDATES)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def run_candidate(
    config: Path,
    seed: int,
    data_path: Path,
    device: str,
    run_dir: Path,
    resume: bool,
) -> dict:
    metric_file = run_dir / "metrics.json"
    if resume and metric_file.exists():
        return json.loads(metric_file.read_text(encoding="utf-8"))
    run_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-u",
        "scripts/train.py",
        "--config",
        str(config),
        "--data-path",
        str(data_path),
        "--seed",
        str(seed),
        "--device",
        device,
        "--output-dir",
        str(run_dir),
        "--set",
        "training.evaluate_test=false",
    ]
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = str(seed)
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("NUMEXPR_NUM_THREADS", "1")
    with (run_dir / "console.log").open("w", encoding="utf-8") as log:
        process = subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
            env=env,
        )
    if process.returncode != 0:
        raise RuntimeError(
            f"Candidate failed: {config}, seed={seed}. See {run_dir / 'console.log'}"
        )
    return json.loads(metric_file.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    root = Path(args.output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for candidate in args.candidates:
        config = Path(candidate)
        if not config.exists():
            raise FileNotFoundError(config)
        name = config.stem
        for seed in args.seeds:
            run_dir = root / name / f"seed_{seed}"
            summary = run_candidate(
                config,
                seed,
                Path(args.data_path),
                args.device,
                run_dir,
                args.resume,
            )
            valid = summary["valid"]
            rank_score = (
                valid["MAE"]
                - 0.12 * valid["Acc7"]
                - 0.04 * valid["Acc2_posneg"]
                - 0.04 * valid["F1_posneg"]
                - 0.02 * valid["Corr"]
            )
            rows.append(
                {
                    "candidate": name,
                    "config": str(config),
                    "seed": seed,
                    "best_epoch": summary["best_epoch"],
                    "selection_score": summary["best_validation_score"],
                    "rank_score": rank_score,
                    "MAE": valid["MAE"],
                    "Corr": valid["Corr"],
                    "Acc7": valid["Acc7"],
                    "Acc2": valid["Acc2_posneg"],
                    "F1": valid["F1_posneg"],
                    "run_dir": str(run_dir),
                }
            )
            print(
                f"{name:24s} seed={seed} "
                f"vMAE={valid['MAE']:.4f} Acc7={100*valid['Acc7']:.2f} "
                f"Acc2={100*valid['Acc2_posneg']:.2f} F1={100*valid['F1_posneg']:.2f}"
            )

    csv_path = root / "screen_rows.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["candidate"], []).append(row)
    ranking = []
    for name, group in grouped.items():
        n = len(group)
        ranking.append(
            {
                "candidate": name,
                "config": group[0]["config"],
                "n": n,
                "selection_score": sum(r["selection_score"] for r in group) / n,
                "rank_score": sum(r["rank_score"] for r in group) / n,
                "MAE": sum(r["MAE"] for r in group) / n,
                "Corr": sum(r["Corr"] for r in group) / n,
                "Acc7": sum(r["Acc7"] for r in group) / n,
                "Acc2": sum(r["Acc2"] for r in group) / n,
                "F1": sum(r["F1"] for r in group) / n,
            }
        )
    ranking.sort(key=lambda row: (row["rank_score"], row["MAE"]))
    (root / "screen_ranking.json").write_text(
        json.dumps(ranking, indent=2), encoding="utf-8"
    )
    with (root / "screen_ranking.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ranking[0]))
        writer.writeheader()
        writer.writerows(ranking)

    print("\nValidation-only ranking")
    print("-" * 88)
    print(f"{'candidate':24s} {'vMAE':>8s} {'Corr':>8s} {'Acc7':>8s} {'Acc2':>8s} {'F1':>8s}")
    for row in ranking:
        print(
            f"{row['candidate']:24s} {row['MAE']:8.4f} {row['Corr']:8.4f} "
            f"{100*row['Acc7']:8.2f} {100*row['Acc2']:8.2f} {100*row['F1']:8.2f}"
        )
    print(f"\nSaved: {root / 'screen_ranking.csv'}")


if __name__ == "__main__":
    main()
