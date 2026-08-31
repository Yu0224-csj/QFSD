from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

try:
    from sklearn.model_selection import StratifiedGroupKFold
except ImportError:  # pragma: no cover - older sklearn fallback
    StratifiedGroupKFold = None  # type: ignore[assignment]

from .collate import collate_multimodal
from .loader import _seed_worker
from .mmsa_pickle import MMSAPickleDataset


def extract_group_id(sample_id: Any) -> str:
    """Extract the source-video identifier from common MMSA segment IDs.

    Public MOSI/MOSEI pickles usually use IDs such as ``video_id[segment]``.
    The fallbacks below are intentionally conservative and are recorded in the
    fold manifest so that users can audit the resulting groups.
    """
    if isinstance(sample_id, bytes):
        value = sample_id.decode("utf-8", errors="replace")
    elif isinstance(sample_id, (tuple, list)) and sample_id:
        value = str(sample_id[0])
    else:
        value = str(sample_id)
    value = value.strip()
    if not value:
        return "<empty>"

    # Standard MMSA pattern: video_id[utterance_index]
    if "[" in value:
        return value.split("[", 1)[0]
    if "(" in value and value.endswith(")"):
        return value.split("(", 1)[0]

    # Some exports append a numeric segment index with an underscore/hyphen.
    match = re.match(r"^(.*?)[_-](\d+)$", value)
    if match and match.group(1):
        return match.group(1)
    return value


class CombinedMMSADataset(Dataset):
    """Concatenate official train and validation splits with metadata access."""

    def __init__(self, datasets: Sequence[MMSAPickleDataset]) -> None:
        if not datasets:
            raise ValueError("CombinedMMSADataset requires at least one dataset")
        self.datasets = list(datasets)
        self.concat = ConcatDataset(self.datasets)
        self.ids: list[Any] = []
        self.labels: list[np.ndarray] = []
        self.raw_text: list[str] = []
        for dataset in self.datasets:
            self.ids.extend(dataset.ids)
            self.labels.extend(dataset.labels)
            self.raw_text.extend(dataset.raw_text)
        self.labels_array = np.asarray(self.labels, dtype=np.float32).reshape(-1, 1)

    def __len__(self) -> int:
        return len(self.concat)

    def __getitem__(self, index: int):
        return self.concat[index]

    @property
    def text_is_bert_tokens(self) -> bool:
        return self.datasets[0].text_is_bert_tokens

    def feature_dims(self) -> dict[str, int]:
        return self.datasets[0].feature_dims()


def _dataset_kwargs(data_cfg: dict[str, Any]) -> dict[str, Any]:
    path = data_cfg.get("path")
    if not path:
        raise ValueError("data.path must be set")
    return {
        "path": path,
        "text_key": data_cfg.get("text_key", "auto"),
        "label_key": data_cfg.get("label_key", "regression_labels"),
        "normalize_audio": bool(data_cfg.get("normalize_audio", False)),
        "normalize_vision": bool(data_cfg.get("normalize_vision", False)),
    }


def build_train_valid_combined(
    data_cfg: dict[str, Any],
) -> CombinedMMSADataset:
    """Load only official train+valid for development.

    The official test split is intentionally not opened here.  This lets the
    CV script freeze folds, checkpoints, and OOF calibration before any test
    labels or features are instantiated.
    """
    kwargs = _dataset_kwargs(data_cfg)
    train = MMSAPickleDataset(split="train", **kwargs)
    valid = MMSAPickleDataset(split="valid", **kwargs)
    return CombinedMMSADataset([train, valid])


def build_test_dataset(data_cfg: dict[str, Any]) -> MMSAPickleDataset:
    """Open the official test split only after development decisions freeze."""
    return MMSAPickleDataset(split="test", **_dataset_kwargs(data_cfg))


def make_group_folds(
    dataset: CombinedMMSADataset,
    n_splits: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    indices = np.arange(len(dataset), dtype=np.int64)
    labels = np.clip(np.rint(dataset.labels_array.reshape(-1)), -3, 3).astype(np.int64)
    groups = np.asarray([extract_group_id(item) for item in dataset.ids], dtype=object)
    unique_groups = np.unique(groups)
    if len(unique_groups) < n_splits:
        raise ValueError(
            f"Only {len(unique_groups)} unique source groups for {n_splits} folds"
        )

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    if StratifiedGroupKFold is not None:
        try:
            splitter = StratifiedGroupKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=seed,
            )
            folds = [
                (train.astype(np.int64), valid.astype(np.int64))
                for train, valid in splitter.split(indices, labels, groups)
            ]
        except ValueError:
            folds = []
    if not folds:
        splitter = GroupKFold(n_splits=n_splits)
        folds = [
            (train.astype(np.int64), valid.astype(np.int64))
            for train, valid in splitter.split(indices, labels, groups)
        ]

    # Hard guard: no source video may leak between a fold's train and validation.
    for fold_index, (train_idx, valid_idx) in enumerate(folds):
        train_groups = set(groups[train_idx].tolist())
        valid_groups = set(groups[valid_idx].tolist())
        overlap = train_groups.intersection(valid_groups)
        if overlap:
            raise RuntimeError(
                f"Group leakage in fold {fold_index}: {sorted(overlap)[:5]}"
            )
    return folds


def build_subset_loader(
    dataset: Dataset,
    indices: Iterable[int] | None,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    seed: int,
) -> DataLoader:
    selected: Dataset
    if indices is None:
        selected = dataset
    else:
        selected = Subset(dataset, list(map(int, indices)))
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        selected,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        drop_last=False,
        collate_fn=collate_multimodal,
        worker_init_fn=_seed_worker,
        generator=generator,
        persistent_workers=False,
    )
