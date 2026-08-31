from __future__ import annotations

import math

import torch

from qfsd.types import MultimodalBatch


def _copy_batch(batch: MultimodalBatch) -> MultimodalBatch:
    return MultimodalBatch(
        text=batch.text.clone(),
        audio=batch.audio.clone(),
        vision=batch.vision.clone(),
        text_mask=batch.text_mask.clone(),
        audio_mask=batch.audio_mask.clone(),
        vision_mask=batch.vision_mask.clone(),
        labels=batch.labels.clone(),
        ids=list(batch.ids),
        raw_text=list(batch.raw_text),
    )


def corrupt_audio_snr(batch: MultimodalBatch, snr_db: float) -> MultimodalBatch:
    out = _copy_batch(batch)
    signal = out.audio
    mask = out.audio_mask.unsqueeze(-1).to(signal.dtype)
    power = (signal.square() * mask).sum(dim=(1, 2), keepdim=True) / mask.sum(
        dim=(1, 2), keepdim=True
    ).clamp_min(1.0)
    noise_power = power / (10.0 ** (snr_db / 10.0))
    noise = torch.randn_like(signal) * noise_power.clamp_min(1e-12).sqrt()
    out.audio = signal + noise * mask
    return out


def corrupt_visual_mask(batch: MultimodalBatch, ratio: float) -> MultimodalBatch:
    out = _copy_batch(batch)
    ratio = float(max(0.0, min(1.0, ratio)))
    random_keep = torch.rand_like(out.vision_mask.float()) > ratio
    keep = out.vision_mask & random_keep
    keep[:, 0] = out.vision_mask[:, 0]
    out.vision = out.vision * keep.unsqueeze(-1).to(out.vision.dtype)
    out.vision_mask = keep
    return out


def corrupt_text_mask(batch: MultimodalBatch, ratio: float, mask_token_id: int = 103) -> MultimodalBatch:
    out = _copy_batch(batch)
    ratio = float(max(0.0, min(1.0, ratio)))
    eligible = out.text_mask.clone()
    if eligible.shape[1] > 0:
        eligible[:, 0] = False
    selected = (torch.rand_like(eligible.float()) < ratio) & eligible
    if out.text.ndim == 3 and out.text.shape[1] == 3:
        out.text[:, 0, :][selected] = mask_token_id
    else:
        out.text[selected] = 0.0
    return out


def corruption_level_label(level: float) -> float:
    if math.isinf(level):
        return 0.0
    return float(level)
