from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .factorization import PAIR_MEMBERS
from .sai import AFFECTIVE_NAMES


class NuisanceGuidedReliabilityFusion(nn.Module):
    """Content-adaptive factor fusion with nuisance-conditioned relative trust.

    The v0.3 implementation predicts a *relative* modality trust distribution
    with a softmax. Uniform trust is centered to one before entering factor
    logits, so disabling NGRF is exactly the identity calibration.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        dim = int(config["hidden_dim"])
        fusion_dim = int(config.get("fusion_dim", dim))
        inner = max(8, dim // 2)
        self.eta = float(config.get("ngrf_eta", 1.0))
        self.epsilon = float(config.get("ngrf_epsilon", 1e-6))
        self.pair_aggregation = config.get("pair_trust_aggregation", "geometric")
        self.trust_temperature = float(config.get("ngrf_trust_temperature", 1.0))
        self.content_temperature = float(config.get("fusion_temperature", 1.0))
        self.trust_mode = str(config.get("ngrf_trust_mode", "relative_softmax"))

        self.trust_heads = nn.ModuleDict(
            {
                m: nn.Sequential(nn.Linear(dim, inner), nn.GELU(), nn.Linear(inner, 1))
                for m in ("L", "A", "V")
            }
        )
        self.content_scorers = nn.ModuleDict(
            {
                name: nn.Sequential(nn.Linear(dim, inner), nn.GELU(), nn.Linear(inner, 1))
                for name in AFFECTIVE_NAMES
            }
        )
        self.factor_projections = nn.ModuleDict(
            {name: nn.Linear(dim, fusion_dim) for name in AFFECTIVE_NAMES}
        )
        if self.pair_aggregation == "learned":
            self.pair_trust_heads = nn.ModuleDict(
                {
                    pair: nn.Sequential(nn.Linear(2, 8), nn.GELU(), nn.Linear(8, 1), nn.Softplus())
                    for pair in PAIR_MEMBERS
                }
            )
        else:
            self.pair_trust_heads = None

        type_prior = config.get("fusion_type_prior", [0.40, 0.20, 0.40])
        modality_prior = config.get("fusion_modality_prior", [0.60, 0.20, 0.20])
        self.register_buffer(
            "type_prior", torch.tensor(type_prior, dtype=torch.float32) / sum(type_prior)
        )
        self.register_buffer(
            "modality_prior",
            torch.tensor(modality_prior, dtype=torch.float32) / sum(modality_prior),
        )

    def _relative_trust(
        self, pooled_nuisance: dict[str, torch.Tensor], active: bool
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        logits = torch.cat(
            [self.trust_heads[m](pooled_nuisance[m].detach()) for m in ("L", "A", "V")],
            dim=1,
        )
        if self.trust_mode == "relative_softmax":
            probs = torch.softmax(logits / self.trust_temperature, dim=1)
        elif self.trust_mode == "independent_sigmoid":
            probs = torch.sigmoid(logits)
            probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(self.epsilon)
        else:
            raise ValueError(f"Unsupported ngrf_trust_mode: {self.trust_mode}")
        if not active:
            probs = torch.full_like(probs, 1.0 / 3.0)
        trust = {m: probs[:, i : i + 1] for i, m in enumerate(("L", "A", "V"))}
        return trust, logits

    def _pair_trust(self, pair: str, q_m: torch.Tensor, q_n: torch.Tensor) -> torch.Tensor:
        if self.pair_aggregation == "geometric":
            return torch.sqrt((q_m * q_n).clamp_min(self.epsilon))
        if self.pair_aggregation == "minimum":
            return torch.minimum(q_m, q_n)
        if self.pair_aggregation == "product":
            return q_m * q_n
        if self.pair_aggregation == "harmonic":
            return 2.0 * q_m * q_n / (q_m + q_n).clamp_min(self.epsilon)
        assert self.pair_trust_heads is not None
        return self.pair_trust_heads[pair](torch.cat([q_m, q_n], dim=1))

    def _usage_regularization(self, weights: torch.Tensor) -> torch.Tensor:
        eps = self.epsilon
        type_mass = torch.stack(
            [
                weights[:, 0:3].sum(dim=1),
                weights[:, 3:6].sum(dim=1),
                weights[:, 6:9].sum(dim=1),
            ],
            dim=1,
        )
        modality_mass = torch.stack(
            [
                weights[:, 0] + weights[:, 6] + 0.5 * (weights[:, 3] + weights[:, 4]),
                weights[:, 1] + weights[:, 7] + 0.5 * (weights[:, 3] + weights[:, 5]),
                weights[:, 2] + weights[:, 8] + 0.5 * (weights[:, 4] + weights[:, 5]),
            ],
            dim=1,
        )
        type_mean = type_mass.mean(dim=0).clamp_min(eps)
        modality_mean = modality_mass.mean(dim=0).clamp_min(eps)
        type_prior = self.type_prior.to(type_mean)
        modality_prior = self.modality_prior.to(modality_mean)
        type_kl = torch.sum(type_prior * (torch.log(type_prior + eps) - torch.log(type_mean)))
        modality_kl = torch.sum(
            modality_prior * (torch.log(modality_prior + eps) - torch.log(modality_mean))
        )
        return type_kl + modality_kl

    def forward(
        self,
        pooled_affective: dict[str, torch.Tensor],
        pooled_nuisance: dict[str, torch.Tensor],
        active: bool = True,
        weight_mode: str = "content_trust",
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        trust, trust_logits = self._relative_trust(pooled_nuisance, active=active)

        # Center relative trust so uniform q_m=1/3 becomes an identity factor of 1.
        relative = {m: 3.0 * trust[m] for m in ("L", "A", "V")}
        unit_trust: dict[str, torch.Tensor] = {}
        for m in ("L", "A", "V"):
            unit_trust[f"C_{m}"] = relative[m]
            unit_trust[f"P_{m}"] = relative[m]
        for pair, (m, n) in PAIR_MEMBERS.items():
            unit_trust[f"S_{pair}"] = self._pair_trust(pair, relative[m], relative[n])

        content_logits = torch.cat(
            [self.content_scorers[name](pooled_affective[name]) for name in AFFECTIVE_NAMES],
            dim=1,
        )
        content_logits = content_logits / self.content_temperature
        trust_values = torch.cat([unit_trust[name] for name in AFFECTIVE_NAMES], dim=1)
        if weight_mode == "content_trust":
            calibrated = content_logits + self.eta * torch.log(
                trust_values.clamp_min(self.epsilon)
            )
            weights = torch.softmax(calibrated, dim=1)
        elif weight_mode == "content_only":
            weights = torch.softmax(content_logits, dim=1)
        elif weight_mode == "uniform":
            weights = torch.full_like(content_logits, 1.0 / content_logits.shape[1])
        else:
            raise ValueError(f"Unsupported fusion weight mode: {weight_mode}")

        projected = torch.stack(
            [self.factor_projections[name](pooled_affective[name]) for name in AFFECTIVE_NAMES],
            dim=1,
        )
        fused = (weights.unsqueeze(-1) * projected).sum(dim=1)
        usage_loss = self._usage_regularization(weights)
        return fused, weights, trust, trust_logits, content_logits, usage_loss
