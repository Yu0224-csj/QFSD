from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .common import infer_feature_mask, infer_text_mask, sanitize_array


class MMSAPickleDataset(Dataset):
    """Loader for the processed pickle format used by MMSA, DLF, and EMOE.

    The implementation is deliberately permissive because public feature files
    differ slightly in split naming and optional metadata fields.
    """

    def __init__(
        self,
        path: str | Path,
        split: str,
        text_key: str = "auto",
        label_key: str = "regression_labels",
        normalize_audio: bool = False,
        normalize_vision: bool = False,
    ) -> None:
        self.path = Path(path)
        with self.path.open("rb") as handle:
            payload = pickle.load(handle)

        split_aliases = {
            "valid": ("valid", "val", "dev"),
            "val": ("valid", "val", "dev"),
            "train": ("train",),
            "test": ("test",),
        }
        candidates = split_aliases.get(split, (split,))
        found = next((name for name in candidates if name in payload), None)
        if found is None:
            raise KeyError(f"Split {split!r} not found in {self.path}; available={list(payload)}")
        data = payload[found]
        self.split = found

        if text_key == "auto":
            if "text_bert" in data:
                text_key = "text_bert"
            elif "text" in data:
                text_key = "text"
            else:
                raise KeyError("Neither text_bert nor text exists in the feature pickle")

        self.text_key = text_key
        self.text = sanitize_array(data[text_key])
        self.audio = sanitize_array(data["audio"])
        self.vision = sanitize_array(data["vision"])

        raw_labels = np.asarray(data[label_key], dtype=np.float32)
        self.labels = raw_labels.reshape(len(raw_labels), -1)[:, :1]
        self.ids = list(data.get("id", data.get("ids", range(len(self.labels)))))
        self.raw_text = list(data.get("raw_text", [""] * len(self.labels)))

        self.audio_lengths = data.get("audio_lengths")
        self.vision_lengths = data.get("vision_lengths")
        self.text_lengths = data.get("text_lengths")

        if normalize_audio:
            self.audio = self._zscore(self.audio)
        if normalize_vision:
            self.vision = self._zscore(self.vision)

        n = len(self.labels)
        if not (len(self.text) == len(self.audio) == len(self.vision) == n):
            raise ValueError("Mismatched sample counts in multimodal feature pickle")

    @staticmethod
    def _zscore(x: np.ndarray) -> np.ndarray:
        mean = x.mean(axis=(0, 1), keepdims=True)
        std = x.std(axis=(0, 1), keepdims=True)
        return ((x - mean) / np.maximum(std, 1e-6)).astype(np.float32)

    @property
    def text_is_bert_tokens(self) -> bool:
        return self.text.ndim == 3 and self.text.shape[1] == 3

    def feature_dims(self) -> dict[str, int]:
        text_dim = 768 if self.text_is_bert_tokens else int(self.text.shape[-1])
        return {"L": text_dim, "A": int(self.audio.shape[-1]), "V": int(self.vision.shape[-1])}

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, Any]:
        text = self.text[index]
        audio = self.audio[index]
        vision = self.vision[index]

        text_length = None if self.text_lengths is None else int(self.text_lengths[index])
        audio_length = None if self.audio_lengths is None else int(self.audio_lengths[index])
        vision_length = None if self.vision_lengths is None else int(self.vision_lengths[index])

        if text_length is not None and not self.text_is_bert_tokens:
            text_mask = infer_feature_mask(text, text_length)
        else:
            text_mask = infer_text_mask(text)
        audio_mask = infer_feature_mask(audio, audio_length)
        vision_mask = infer_feature_mask(vision, vision_length)

        return {
            "text": torch.from_numpy(text.copy()),
            "audio": torch.from_numpy(audio.copy()),
            "vision": torch.from_numpy(vision.copy()),
            "text_mask": torch.from_numpy(text_mask),
            "audio_mask": torch.from_numpy(audio_mask),
            "vision_mask": torch.from_numpy(vision_mask),
            "label": torch.tensor(self.labels[index], dtype=torch.float32),
            "id": self.ids[index],
            "raw_text": str(self.raw_text[index]),
        }
