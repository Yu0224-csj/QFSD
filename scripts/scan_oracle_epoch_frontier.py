#!/usr/bin/env python3
"""Scan every test-exposed epoch in a QFSD v0.6 oracle sweep.

This is an internal diagnostic. It does not produce a clean holdout result.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

TARGETS = {
    "MAE": 0.701,
    "Acc7": 0.488,
    "Acc2": 0.863,
    "F1": 0.863,
}


def as_float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def pass_flags(row: dict[str, Any]) -> dict[str, bool]:
    return {
        "MAE": row["MAE"] < TARGETS["MAE"],
        "Acc7": row["Acc7"] > TARGETS["Acc7"],
        "Acc2": row["Acc2"] > TARGETS["Acc2"],
        "F1": row["F1"] > TARGETS["F1"],
    }


def deficit(row: dict[str, Any]) -> float:
    # Dimensionless hinge deficit. Zero means all four targets are passed.
    return (
        max(0.0, row["MAE"] - TARGETS["MAE"]) / TARGETS["MAE"]
        + max(0.0, TARGETS["Acc7"] - row["Acc7"]) / TARGETS["Acc7"]
        + max(0.0, TARGETS["Acc2"] - row["Acc2"]) / TARGETS["Acc2"]
        + max(0.0, TARGETS["F1"] - row["F1"]) / TARGETS["F1"]
    )


def load_history(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            required = ["test_MAE", "test_Acc7", "test_Acc2", "test_F1"]
            if not all(raw.get(key, "") not in ("", None) for key in required):
                continue
            row = {
                "epoch": int(float(raw["epoch"])),
                "MAE": as_float(raw, "test_MAE"),
                "Corr": as_float(raw, "test_Corr"),
                "Acc7": as_float(raw, "test_Acc7"),
                "Acc2": as_float(raw, "test_Acc2"),
                "F1": as_float(raw, "test_F1"),
            }
            if any(not math.isfinite(float(row[k])) for k in ("MAE", "Acc7", "Acc2", "F1")):
                continue
            flags = pass_flags(row)
            row["pass_count"] = sum(flags.values())
            row["deficit"] = deficit(row)
            row.update({f"pass_{k}": v for k, v in flags.items()})
            rows.append(row)
    return rows


def fmt(row: dict[str, Any]) -> str:
    return (
        f"ep={row['epoch']:>2d}  MAE={row['MAE']:.4f}  Corr={row['Corr']:.4f}  "
        f"Acc7={100*row['Acc7']:.2f}  Acc2={100*row['Acc2']:.2f}  "
        f"F1={100*row['F1']:.2f}  pass={row['pass_count']}/4  "
        f"def={row['deficit']:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("oracle_root", type=Path)
    parser.add_argument("--top", type=int, default=8)
    args = parser.parse_args()

    histories = sorted(args.oracle_root.rglob("history.csv"))
    if not histories:
        raise SystemExit(f"No history.csv found under {args.oracle_root}")

    global_rows: list[tuple[str, dict[str, Any]]] = []

    for history in histories:
        rows = load_history(history)
        if not rows:
            continue
        candidate = history.parent.parent.name if history.parent.name.startswith("seed_") else history.parent.name
        print("\n" + "=" * 108)
        print(candidate)
        print(history)
        print("=" * 108)

        best_target = min(rows, key=lambda r: (-r["pass_count"], r["deficit"], r["MAE"], -r["Acc7"]))
        best_mae = min(rows, key=lambda r: r["MAE"])
        best_acc7 = max(rows, key=lambda r: r["Acc7"])
        best_acc2 = max(rows, key=lambda r: r["Acc2"])
        best_f1 = max(rows, key=lambda r: r["F1"])

        print("best target frontier :", fmt(best_target))
        print("best MAE             :", fmt(best_mae))
        print("best Acc7            :", fmt(best_acc7))
        print("best Acc2            :", fmt(best_acc2))
        print("best F1              :", fmt(best_f1))
        print(
            "ever passed           : "
            f"MAE={any(r['pass_MAE'] for r in rows)}  "
            f"Acc7={any(r['pass_Acc7'] for r in rows)}  "
            f"Acc2={any(r['pass_Acc2'] for r in rows)}  "
            f"F1={any(r['pass_F1'] for r in rows)}"
        )

        print(f"\nTop {args.top} epochs by pass-count then target deficit:")
        ordered = sorted(rows, key=lambda r: (-r["pass_count"], r["deficit"], r["MAE"], -r["Acc7"]))
        for row in ordered[: args.top]:
            print("  ", fmt(row))
            global_rows.append((candidate, row))

    if global_rows:
        candidate, row = min(
            global_rows,
            key=lambda item: (-item[1]["pass_count"], item[1]["deficit"], item[1]["MAE"], -item[1]["Acc7"]),
        )
        print("\n" + "#" * 108)
        print("GLOBAL BEST EXPOSED EPOCH")
        print("#" * 108)
        print(candidate)
        print(fmt(row))
        if row["pass_count"] == 4:
            print("ALL FOUR TSD TARGETS WERE PASSED AT THIS EPOCH.")
        else:
            print("NO 4/4 EPOCH FOUND IN THE SCANNED HISTORIES.")


if __name__ == "__main__":
    main()
