from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class MultimodalBatch:
    text: torch.Tensor
    audio: torch.Tensor
    vision: torch.Tensor
    text_mask: torch.Tensor
    audio_mask: torch.Tensor
    vision_mask: torch.Tensor
    labels: torch.Tensor
    ids: list[Any] = field(default_factory=list)
    raw_text: list[str] = field(default_factory=list)

    def to(self, device: torch.device | str) -> "MultimodalBatch":
        return MultimodalBatch(
            text=self.text.to(device),
            audio=self.audio.to(device),
            vision=self.vision.to(device),
            text_mask=self.text_mask.to(device),
            audio_mask=self.audio_mask.to(device),
            vision_mask=self.vision_mask.to(device),
            labels=self.labels.to(device),
            ids=self.ids,
            raw_text=self.raw_text,
        )


@dataclass
class QFSDOutput:
    prediction: torch.Tensor
    regression_prediction: torch.Tensor
    ordinal_logits: torch.Tensor | None
    ordinal_prediction: torch.Tensor | None
    binary_logit: torch.Tensor | None
    language_base_prediction: torch.Tensor | None
    final_representation: torch.Tensor
    factor_weights: torch.Tensor
    factor_names: tuple[str, ...]
    trust: dict[str, torch.Tensor]
    trust_logits: torch.Tensor
    mbsa_weights: torch.Tensor
    mbsa_balance_loss: torch.Tensor
    fusion_balance_loss: torch.Tensor
    raw_factors: dict[str, torch.Tensor]
    raw_masks: dict[str, torch.Tensor]
    directional_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]]
    refined_factors: dict[str, torch.Tensor]
    pooled_factors: dict[str, torch.Tensor]
    pooled_directional_factors: dict[str, torch.Tensor]
    group_predictions: dict[str, torch.Tensor]
    modality_predictions: dict[str, torch.Tensor]
    expert_predictions: dict[str, torch.Tensor]
    expert_weights: torch.Tensor | None
    expert_router_logits: torch.Tensor | None
    expert_features: dict[str, torch.Tensor]
    attractor_gates: dict[str, torch.Tensor]
    factor_type_logits: dict[str, torch.Tensor]
    reconstructions: dict[str, torch.Tensor]
    auxiliary_predictions: dict[str, torch.Tensor]
    encoded_modalities: dict[str, torch.Tensor]
    modality_masks: dict[str, torch.Tensor]


@dataclass
class TSDOutput:
    prediction: torch.Tensor
    final_representation: torch.Tensor
    subspace_weights: torch.Tensor
    subspace_names: tuple[str, ...]
    raw_subspaces: dict[str, torch.Tensor]
    subspace_masks: dict[str, torch.Tensor]
    directional_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]]
    refined_subspaces: dict[str, torch.Tensor]
    pooled_subspaces: dict[str, torch.Tensor]
    supervisor_logits: dict[str, torch.Tensor]
    encoded_modalities: dict[str, torch.Tensor]
    modality_masks: dict[str, torch.Tensor]
