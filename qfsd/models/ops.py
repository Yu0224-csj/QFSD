from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def ensure_nonempty_mask(mask: torch.Tensor) -> torch.Tensor:
    mask = mask.bool().clone()
    empty = ~mask.any(dim=1)
    if empty.any():
        mask[empty, 0] = True
    return mask


def masked_mean(x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mask = ensure_nonempty_mask(mask)
    weight = mask.unsqueeze(-1).to(x.dtype)
    return (x * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(eps)


def masked_adaptive_pool(
    x: torch.Tensor, mask: torch.Tensor, target_length: int | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministically reduce long masked sequences.

    CUDA's adaptive-average-pooling backward is rejected when strict
    deterministic algorithms are enabled.  This implementation uses the same
    adaptive bin boundaries (floor for the start and ceil for the end), but
    computes every masked bin with explicit reductions.  It therefore retains
    the intended mask-aware pooling semantics without invoking the
    non-deterministic CUDA backward kernel.
    """
    mask = ensure_nonempty_mask(mask)
    if target_length is None or x.shape[1] <= target_length:
        return x, mask
    if target_length <= 0:
        raise ValueError(f"target_length must be positive, got {target_length}")

    source_length = int(x.shape[1])
    pooled_bins: list[torch.Tensor] = []
    pooled_validity: list[torch.Tensor] = []

    for index in range(int(target_length)):
        start = (index * source_length) // int(target_length)
        end = math.ceil(((index + 1) * source_length) / int(target_length))
        end = max(end, start + 1)

        segment = x[:, start:end]
        segment_mask = mask[:, start:end]
        weight = segment_mask.unsqueeze(-1).to(x.dtype)
        denominator = weight.sum(dim=1)
        numerator = (segment * weight).sum(dim=1)

        pooled_bins.append(numerator / denominator.clamp_min(1.0e-8))
        pooled_validity.append(denominator.squeeze(-1) > 0)

    pooled = torch.stack(pooled_bins, dim=1)
    pooled_mask = torch.stack(pooled_validity, dim=1)
    return pooled, ensure_nonempty_mask(pooled_mask)

def concat_sequences(
    tensors: list[torch.Tensor], masks: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(tensors) != len(masks):
        raise ValueError("tensors and masks must have equal length")
    return torch.cat(tensors, dim=1), torch.cat(masks, dim=1)


def masked_center_normalize(
    x: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1.0e-6,
) -> torch.Tensor:
    """Mask, center, and normalize with a finite zero-variance gradient.

    The historical implementation used ``sqrt(energy).clamp_min(eps)``.
    At ``energy == 0``, autograd evaluates the singular derivative of
    ``sqrt`` before the clamp; the resulting ``0 * inf`` produces NaN
    gradients even though the forward value is finite.  Clamp the squared
    norm *before* the square root (implemented with ``rsqrt``) so constant
    or collapsed factor channels have a well-defined zero gradient.
    """
    mask = ensure_nonempty_mask(mask)
    weight = mask.unsqueeze(-1).to(x.dtype)
    count = weight.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (x * weight).sum(dim=1, keepdim=True) / count
    centered = (x - mean) * weight
    energy = centered.square().sum(dim=1, keepdim=True)
    inv_norm = torch.rsqrt(energy.clamp_min(float(eps) ** 2))
    return centered * inv_norm
