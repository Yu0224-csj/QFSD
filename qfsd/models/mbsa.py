from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn


class ModalityBalancedSharedAdmission(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        dim = int(config["hidden_dim"])
        self.temperature = float(config.get("mbsa_temperature", 1.0))
        self.entropy_floor = float(config.get("mbsa_entropy_floor", 0.65))
        self.entropy_weight = float(config.get("mbsa_entropy_weight", 0.1))
        inner = max(8, dim // 2)
        self.scorer = nn.Sequential(nn.Linear(dim, inner), nn.Tanh(), nn.Linear(inner, 1))

    def forward(
        self, pooled_globals: dict[str, torch.Tensor], active: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        modalities = ("L", "A", "V")
        logits = torch.cat([self.scorer(pooled_globals[m]) for m in modalities], dim=1)
        raw_weights = torch.softmax(logits / self.temperature, dim=1)
        if active:
            weights = raw_weights
            batch_mean = weights.mean(dim=0).clamp_min(1e-8)
            uniform = torch.full_like(batch_mean, 1.0 / len(modalities))
            kl = torch.sum(uniform * (torch.log(uniform) - torch.log(batch_mean)))
            entropy = -(weights.clamp_min(1e-8) * torch.log(weights.clamp_min(1e-8))).sum(dim=1)
            floor_penalty = torch.relu(self.entropy_floor - entropy).square().mean()
            balance_loss = kl + self.entropy_weight * floor_penalty
        else:
            weights = torch.full_like(raw_weights, 1.0 / len(modalities))
            balance_loss = logits.sum() * 0.0
        return weights, balance_loss
