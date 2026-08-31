from __future__ import annotations

from typing import Any

import torch

from qfsd.types import MultimodalBatch


def _pad_features(items: list[torch.Tensor]) -> torch.Tensor:
    if items[0].ndim == 2 and items[0].shape[0] == 3 and not torch.is_floating_point(items[0]):
        # Rare integer BERT token triples. Public MMSA files usually store them as float32.
        max_len = max(x.shape[-1] for x in items)
        out = items[0].new_zeros((len(items), 3, max_len))
        for i, x in enumerate(items):
            out[i, :, : x.shape[-1]] = x
        return out
    if items[0].ndim == 2 and items[0].shape[0] == 3:
        max_len = max(x.shape[-1] for x in items)
        out = items[0].new_zeros((len(items), 3, max_len))
        for i, x in enumerate(items):
            out[i, :, : x.shape[-1]] = x
        return out
    return torch.nn.utils.rnn.pad_sequence(items, batch_first=True)


def collate_multimodal(samples: list[dict[str, Any]]) -> MultimodalBatch:
    return MultimodalBatch(
        text=_pad_features([x["text"] for x in samples]),
        audio=torch.nn.utils.rnn.pad_sequence([x["audio"] for x in samples], batch_first=True),
        vision=torch.nn.utils.rnn.pad_sequence([x["vision"] for x in samples], batch_first=True),
        text_mask=torch.nn.utils.rnn.pad_sequence(
            [x["text_mask"].bool() for x in samples], batch_first=True, padding_value=False
        ),
        audio_mask=torch.nn.utils.rnn.pad_sequence(
            [x["audio_mask"].bool() for x in samples], batch_first=True, padding_value=False
        ),
        vision_mask=torch.nn.utils.rnn.pad_sequence(
            [x["vision_mask"].bool() for x in samples], batch_first=True, padding_value=False
        ),
        labels=torch.stack([x["label"].reshape(-1)[:1] for x in samples], dim=0),
        ids=[x.get("id") for x in samples],
        raw_text=[x.get("raw_text", "") for x in samples],
    )
