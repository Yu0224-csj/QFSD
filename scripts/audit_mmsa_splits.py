#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter

import numpy as np

from qfsd.data.mmsa_pickle import MMSAPickleDataset
from qfsd.data.group_cv import extract_group_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit MMSA split label/group shift")
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--text-key", default="auto")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "valid"],
        choices=["train", "valid", "test"],
        help=(
            "Splits to inspect. Default excludes test so development can be "
            "frozen before official test access."
        ),
    )
    args = parser.parse_args()

    for split in args.splits:
        dataset = MMSAPickleDataset(args.data_path, split, text_key=args.text_key)
        labels = dataset.labels.reshape(-1)
        rounded = np.clip(np.rint(labels), -3, 3).astype(int)
        groups = [extract_group_id(item) for item in dataset.ids]
        counts = Counter(rounded.tolist())
        print()
        print("=" * 76)
        print(split)
        print("=" * 76)
        print("samples:", len(dataset))
        print("groups :", len(set(groups)))
        print("mean   :", float(labels.mean()))
        print("std    :", float(labels.std()))
        print("median :", float(np.median(labels)))
        print("positive/zero/negative:", int((labels > 0).sum()), int((labels == 0).sum()), int((labels < 0).sum()))
        print("rounded classes:", dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
