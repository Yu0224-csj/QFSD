from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from .encoders import ReconstructionDecoder, TokenMLP


MODALITIES = ("L", "A", "V")
PAIRS = ("LA", "LV", "AV")
PAIR_MEMBERS = {"LA": ("L", "A"), "LV": ("L", "V"), "AV": ("A", "V")}


@dataclass
class FactorizationResult:
    factors: dict[str, torch.Tensor]
    masks: dict[str, torch.Tensor]
    directional_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]]
    source_factor_sets: dict[str, list[torch.Tensor]]
    reconstructions: dict[str, torch.Tensor]


class QuadFactorizer(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        dim = int(config["hidden_dim"])
        layers = int(config.get("factor_layers", 2))
        dropout = float(config.get("factor_dropout", 0.1))

        self.global_encoder = TokenMLP(dim, layers=layers, dropout=dropout)
        self.private_encoders = nn.ModuleDict(
            {m: TokenMLP(dim, layers=layers, dropout=dropout) for m in MODALITIES}
        )
        self.nuisance_encoders = nn.ModuleDict(
            {m: TokenMLP(dim, layers=layers, dropout=dropout) for m in MODALITIES}
        )
        self.pair_source_projections = nn.ModuleDict(
            {
                f"{pair}_{m}": nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim))
                for pair, members in PAIR_MEMBERS.items()
                for m in members
            }
        )
        self.pair_cores = nn.ModuleDict(
            {pair: TokenMLP(dim, layers=layers, dropout=dropout) for pair in PAIRS}
        )
        self.source_embeddings = nn.ParameterDict(
            {m: nn.Parameter(torch.randn(1, 1, dim) * 0.02) for m in MODALITIES}
        )
        self.decoders = nn.ModuleDict(
            {m: ReconstructionDecoder(dim, dropout=dropout) for m in MODALITIES}
        )

    def forward(
        self, encoded: dict[str, torch.Tensor], masks: dict[str, torch.Tensor]
    ) -> FactorizationResult:
        factors: dict[str, torch.Tensor] = {}
        factor_masks: dict[str, torch.Tensor] = {}
        directional: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        for m in MODALITIES:
            factors[f"C_{m}"] = self.global_encoder(encoded[m])
            factors[f"P_{m}"] = self.private_encoders[m](encoded[m])
            factors[f"N_{m}"] = self.nuisance_encoders[m](encoded[m])
            factor_masks[f"C_{m}"] = masks[m]
            factor_masks[f"P_{m}"] = masks[m]
            factor_masks[f"N_{m}"] = masks[m]

        directional_by_source: dict[str, list[torch.Tensor]] = {m: [] for m in MODALITIES}
        for pair in PAIRS:
            m, n = PAIR_MEMBERS[pair]
            m_view = self.pair_cores[pair](self.pair_source_projections[f"{pair}_{m}"](encoded[m]))
            n_view = self.pair_cores[pair](self.pair_source_projections[f"{pair}_{n}"](encoded[n]))
            directional[pair] = (m_view, n_view)
            directional_by_source[m].append(m_view)
            directional_by_source[n].append(n_view)
            pair_sequence = torch.cat(
                [m_view + self.source_embeddings[m], n_view + self.source_embeddings[n]], dim=1
            )
            factors[f"S_{pair}"] = pair_sequence
            factor_masks[f"S_{pair}"] = torch.cat([masks[m], masks[n]], dim=1)

        source_factor_sets: dict[str, list[torch.Tensor]] = {}
        reconstructions: dict[str, torch.Tensor] = {}
        for m in MODALITIES:
            source_factors = [
                factors[f"C_{m}"],
                directional_by_source[m][0],
                directional_by_source[m][1],
                factors[f"P_{m}"],
                factors[f"N_{m}"],
            ]
            source_factor_sets[m] = source_factors
            reconstructions[m] = self.decoders[m](torch.cat(source_factors, dim=-1))

        return FactorizationResult(
            factors=factors,
            masks=factor_masks,
            directional_pairs=directional,
            source_factor_sets=source_factor_sets,
            reconstructions=reconstructions,
        )
