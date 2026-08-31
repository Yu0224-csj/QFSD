from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticMSADataset(Dataset):
    """Deterministic toy data with global, pairwise, private, and nuisance signals.

    This is only for smoke tests and debugging; it is not a scientific benchmark.
    """

    def __init__(
        self,
        size: int = 128,
        seed: int = 7,
        lengths: dict[str, int] | None = None,
        dims: dict[str, int] | None = None,
    ) -> None:
        self.size = int(size)
        self.lengths = lengths or {"L": 12, "A": 18, "V": 15}
        self.dims = dims or {"L": 16, "A": 12, "V": 10}
        rng = np.random.default_rng(seed)

        global_signal = rng.normal(size=(size, 1)).astype(np.float32)
        pair_la = rng.normal(size=(size, 1)).astype(np.float32)
        pair_lv = rng.normal(size=(size, 1)).astype(np.float32)
        pair_av = rng.normal(size=(size, 1)).astype(np.float32)
        private = {m: rng.normal(size=(size, 1)).astype(np.float32) for m in ("L", "A", "V")}
        nuisance = {m: rng.normal(size=(size, 1)).astype(np.float32) for m in ("L", "A", "V")}

        label = (
            0.75 * global_signal
            + 0.22 * pair_la
            + 0.18 * pair_lv
            + 0.20 * pair_av
            + 0.25 * private["L"]
            + 0.12 * private["A"]
            + 0.10 * private["V"]
            + 0.05 * rng.normal(size=(size, 1))
        ).astype(np.float32)
        label = np.clip(label, -3.0, 3.0)

        pair_map = {
            "L": pair_la + pair_lv,
            "A": pair_la + pair_av,
            "V": pair_lv + pair_av,
        }
        self.features: dict[str, np.ndarray] = {}
        self.masks: dict[str, np.ndarray] = {}
        for modality in ("L", "A", "V"):
            t = self.lengths[modality]
            d = self.dims[modality]
            basis = rng.normal(size=(4, d)).astype(np.float32)
            temporal = np.sin(np.linspace(0.0, math.pi * 2.0, t, dtype=np.float32))[None, :, None]
            noise = rng.normal(scale=0.25, size=(size, t, d)).astype(np.float32)
            x = (
                global_signal[:, None, :] * basis[0][None, None, :]
                + pair_map[modality][:, None, :] * basis[1][None, None, :]
                + private[modality][:, None, :] * basis[2][None, None, :]
                + nuisance[modality][:, None, :] * basis[3][None, None, :]
                + 0.10 * temporal * basis[2][None, None, :]
                + noise
            )
            masks = np.ones((size, t), dtype=np.bool_)
            for i in range(size):
                valid = int(rng.integers(max(2, t // 2), t + 1))
                masks[i, valid:] = False
                x[i, valid:] = 0.0
            self.features[modality] = x.astype(np.float32)
            self.masks[modality] = masks

        self.labels = label

    def feature_dims(self) -> dict[str, int]:
        return dict(self.dims)

    @property
    def text_is_bert_tokens(self) -> bool:
        return False

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "text": torch.from_numpy(self.features["L"][index].copy()),
            "audio": torch.from_numpy(self.features["A"][index].copy()),
            "vision": torch.from_numpy(self.features["V"][index].copy()),
            "text_mask": torch.from_numpy(self.masks["L"][index].copy()),
            "audio_mask": torch.from_numpy(self.masks["A"][index].copy()),
            "vision_mask": torch.from_numpy(self.masks["V"][index].copy()),
            "label": torch.tensor(self.labels[index], dtype=torch.float32),
            "id": f"synthetic-{index}",
            "raw_text": "synthetic sample",
        }
