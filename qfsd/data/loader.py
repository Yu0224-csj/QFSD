from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .collate import collate_multimodal
from .mmsa_pickle import MMSAPickleDataset
from .synthetic import SyntheticMSADataset


def _make_dataset(data_cfg: dict[str, Any], split: str):
    kind = data_cfg.get("kind", "mmsa_pickle")
    if kind == "synthetic":
        sizes = data_cfg.get("sizes", {"train": 96, "valid": 32, "test": 32})
        seed_offsets = {"train": 0, "valid": 1000, "test": 2000}
        return SyntheticMSADataset(
            size=int(sizes[split]),
            seed=int(data_cfg.get("seed", 7)) + seed_offsets[split],
            lengths=data_cfg.get("lengths"),
            dims=data_cfg.get("feature_dims"),
        )
    if kind == "mmsa_pickle":
        path = data_cfg.get("path")
        if not path:
            raise ValueError("data.path must be set for mmsa_pickle datasets")
        return MMSAPickleDataset(
            path=path,
            split=split,
            text_key=data_cfg.get("text_key", "auto"),
            label_key=data_cfg.get("label_key", "regression_labels"),
            normalize_audio=bool(data_cfg.get("normalize_audio", False)),
            normalize_vision=bool(data_cfg.get("normalize_vision", False)),
        )
    raise ValueError(f"Unsupported data.kind: {kind}")


def _seed_worker(worker_id: int) -> None:
    # torch.initial_seed() is derived from the split-specific DataLoader
    # generator, so Python and NumPy randomness become reproducible as well.
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def build_dataloaders(config: dict[str, Any]) -> tuple[dict[str, DataLoader], dict[str, Any]]:
    data_cfg = config["data"]
    train_cfg = config["training"]
    base_seed = int(config.get("experiment", {}).get("seed", 1111))
    split_offsets = {"train": 0, "valid": 10_000, "test": 20_000}
    datasets = {split: _make_dataset(data_cfg, split) for split in ("train", "valid", "test")}

    loaders: dict[str, DataLoader] = {}
    for split, dataset in datasets.items():
        generator = torch.Generator()
        generator.manual_seed(base_seed + split_offsets[split])
        loaders[split] = DataLoader(
            dataset,
            batch_size=int(train_cfg.get("batch_size", 16)),
            shuffle=split == "train",
            num_workers=int(train_cfg.get("num_workers", 0)),
            pin_memory=bool(train_cfg.get("pin_memory", True)),
            drop_last=bool(train_cfg.get("drop_last", False) and split == "train"),
            collate_fn=collate_multimodal,
            worker_init_fn=_seed_worker,
            generator=generator,
            persistent_workers=False,
        )

    metadata = {
        "feature_dims": datasets["train"].feature_dims(),
        "text_is_bert_tokens": datasets["train"].text_is_bert_tokens,
        "sizes": {k: len(v) for k, v in datasets.items()},
    }
    return loaders, metadata
