from __future__ import annotations

import itertools

import torch

from qfsd.models.ops import masked_center_normalize


def cross_covariance_penalty(
    factor_sets: dict[str, list[torch.Tensor]], masks: dict[str, torch.Tensor]
) -> torch.Tensor:
    """Cross-factor covariance in float32 for AMP stability."""
    losses: list[torch.Tensor] = []
    for modality, factors in factor_sets.items():
        if not factors:
            continue
        mask = masks[modality]
        with torch.autocast(device_type=factors[0].device.type, enabled=False):
            factors32 = [factor.float() for factor in factors]
            normalized = [masked_center_normalize(factor, mask) for factor in factors32]
            denom = mask.sum(dim=1).clamp_min(1).float()
            for left, right in itertools.combinations(normalized, 2):
                cov = torch.einsum("btd,bte->bde", left, right) / denom[:, None, None]
                losses.append(cov.square().mean())
    if not losses:
        raise ValueError("No factor pairs were available for orthogonality loss")
    return torch.stack(losses).mean()


def masked_reconstruction_loss(
    reconstructions: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    masks: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Masked reconstruction MSE in float32 for AMP stability."""
    losses: list[torch.Tensor] = []
    for modality, prediction in reconstructions.items():
        with torch.autocast(device_type=prediction.device.type, enabled=False):
            prediction32 = prediction.float()
            target32 = targets[modality].float()
            mask = masks[modality].unsqueeze(-1).float()
            squared = (prediction32 - target32).square() * mask
            denom = mask.sum() * target32.shape[-1]
            losses.append(squared.sum() / denom.clamp_min(1.0))
    return torch.stack(losses).mean()
