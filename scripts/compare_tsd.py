#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


TSD_ALIGNED = {
    "MAE": 0.701,
    "Acc7": 0.488,
    "Acc2_posneg": 0.863,
    "F1_posneg": 0.863,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare five-seed aggregate against TSD aligned MOSI")
    parser.add_argument("aggregate")
    args = parser.parse_args()
    aggregate = json.loads(Path(args.aggregate).read_text(encoding="utf-8"))
    metrics = {key: aggregate[key]["mean"] for key in TSD_ALIGNED}
    checks = {
        "MAE": metrics["MAE"] < TSD_ALIGNED["MAE"],
        "Acc7": metrics["Acc7"] > TSD_ALIGNED["Acc7"],
        "Acc2_posneg": metrics["Acc2_posneg"] > TSD_ALIGNED["Acc2_posneg"],
        "F1_posneg": metrics["F1_posneg"] > TSD_ALIGNED["F1_posneg"],
    }
    print(f"{'metric':16s} {'QFSD':>10s} {'TSD':>10s} {'pass':>8s}")
    print("-" * 48)
    for key in ("MAE", "Acc7", "Acc2_posneg", "F1_posneg"):
        q = metrics[key]
        t = TSD_ALIGNED[key]
        if key == "MAE":
            print(f"{key:16s} {q:10.4f} {t:10.4f} {str(checks[key]):>8s}")
        else:
            print(f"{key:16s} {100*q:9.2f}% {100*t:9.2f}% {str(checks[key]):>8s}")
    if all(checks.values()):
        print("\nALL FOUR TSD TARGETS EXCEEDED.")
    else:
        print("\nTSD is not yet exceeded on every target. Do not claim superiority.")


if __name__ == "__main__":
    main()
