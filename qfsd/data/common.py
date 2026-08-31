from __future__ import annotations

from typing import Sequence

import numpy as np
import torch


def sanitize_array(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    return array.astype(np.float32, copy=False)


def infer_feature_mask(features: np.ndarray, length: int | None = None) -> np.ndarray:
    if features.ndim < 2:
        raise ValueError(f"Expected sequence features, got shape {features.shape}")
    seq_len = features.shape[-2]
    if length is not None:
        mask = np.zeros(seq_len, dtype=np.bool_)
        mask[: max(1, min(int(length), seq_len))] = True
        return mask
    magnitude = np.abs(features).sum(axis=-1)
    mask = magnitude > 0
    if not mask.any():
        mask[0] = True
    return mask.astype(np.bool_)


def infer_text_mask(text: np.ndarray) -> np.ndarray:
    if text.ndim == 2 and text.shape[0] == 3:
        mask = text[1] > 0
        if not mask.any():
            mask[0] = True
        return mask.astype(np.bool_)
    return infer_feature_mask(text)


def pad_sequence_tensors(tensors: Sequence[torch.Tensor], pad_value: float = 0.0) -> torch.Tensor:
    if not tensors:
        raise ValueError("Cannot pad an empty tensor list")
    return torch.nn.utils.rnn.pad_sequence(tensors, batch_first=True, padding_value=pad_value)
