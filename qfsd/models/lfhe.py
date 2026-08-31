from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .attention import CrossAttentionBlock, SelfAttentionBlock
from .factorization import MODALITIES, PAIR_MEMBERS
from .ops import masked_mean


EXPERT_NAMES = (
    "language",
    "audio_to_language",
    "vision_to_language",
    "global",
    "pair",
    "private",
    "fused",
)


class LanguageFocusedHierarchicalExperts(nn.Module):
    """Language-focused hierarchical experts over role-aware QFSD factors.

    The module is deliberately downstream of factor allocation. It first
    reconstructs one source-aware affective sequence per modality from the
    global, pairwise, and private-affective factors. The original encoded
    language sequence can be retained as a semantic anchor. Language then acts
    as the query for directed A->L and V->L cross-attention, following the
    language-focused principle used by DLF-style MSA systems.

    Seven branch predictors are kept: language self, A->L, V->L, global,
    pairwise, private, and the original factor-fusion branch. A sample-adaptive
    router produces a label-free mixture at inference. During training the
    router can be supervised by detached branch errors in ``QFSDObjective``.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        hidden = int(config["hidden_dim"])
        fusion_dim = int(config.get("fusion_dim", hidden))
        heads = int(config.get("lfhe_num_heads", config.get("num_heads", 4)))
        if hidden % heads != 0:
            raise ValueError("model.hidden_dim must be divisible by model.lfhe_num_heads")
        ffn_dim = int(config.get("lfhe_ffn_dim", max(hidden * 2, 64)))
        attention_dropout = float(
            config.get("lfhe_attention_dropout", config.get("attention_dropout", 0.1))
        )
        output_dropout = float(config.get("output_dropout", 0.2))
        layers = max(1, int(config.get("lfhe_layers", 1)))

        self.hidden = hidden
        self.fusion_dim = fusion_dim
        self.include_raw_language = bool(config.get("lfhe_include_raw_language", True))
        self.router_temperature = float(config.get("hierarchical_router_temperature", 0.75))
        self.router_prior_strength = float(
            config.get("hierarchical_router_prior_strength", 0.0)
        )
        self.router_blend_scale = float(config.get("hierarchical_router_blend_scale", 1.0))
        self.epsilon = float(config.get("hierarchical_router_epsilon", 1.0e-6))

        language_width = hidden * (5 if self.include_raw_language else 4)
        self.source_sequence_projection = nn.ModuleDict(
            {
                "L": nn.Sequential(
                    nn.Linear(language_width, hidden),
                    nn.GELU(),
                    nn.LayerNorm(hidden),
                    nn.Dropout(attention_dropout),
                ),
                "A": nn.Sequential(
                    nn.Linear(hidden * 4, hidden),
                    nn.GELU(),
                    nn.LayerNorm(hidden),
                    nn.Dropout(attention_dropout),
                ),
                "V": nn.Sequential(
                    nn.Linear(hidden * 4, hidden),
                    nn.GELU(),
                    nn.LayerNorm(hidden),
                    nn.Dropout(attention_dropout),
                ),
            }
        )

        self.language_memory = nn.ModuleList(
            [
                SelfAttentionBlock(hidden, heads, ffn_dim, attention_dropout)
                for _ in range(layers)
            ]
        )
        self.audio_cross = nn.ModuleList(
            [
                CrossAttentionBlock(hidden, heads, ffn_dim, attention_dropout)
                for _ in range(layers)
            ]
        )
        self.vision_cross = nn.ModuleList(
            [
                CrossAttentionBlock(hidden, heads, ffn_dim, attention_dropout)
                for _ in range(layers)
            ]
        )
        self.audio_memory = nn.ModuleList(
            [
                SelfAttentionBlock(hidden, heads, ffn_dim, attention_dropout)
                for _ in range(layers)
            ]
        )
        self.vision_memory = nn.ModuleList(
            [
                SelfAttentionBlock(hidden, heads, ffn_dim, attention_dropout)
                for _ in range(layers)
            ]
        )

        gate_hidden = max(8, hidden // 2)
        self.audio_gate = nn.Sequential(
            nn.Linear(hidden * 2, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, 1),
            nn.Sigmoid(),
        )
        self.vision_gate = nn.Sequential(
            nn.Linear(hidden * 2, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, 1),
            nn.Sigmoid(),
        )

        self.feature_projections = nn.ModuleDict()
        for name in EXPERT_NAMES:
            input_dim = fusion_dim if name == "fused" else hidden
            self.feature_projections[name] = nn.Sequential(
                nn.Linear(input_dim, fusion_dim),
                nn.GELU(),
                nn.LayerNorm(fusion_dim),
                nn.Dropout(output_dropout),
            )

        expert_hidden = max(16, fusion_dim // 2)
        self.expert_heads = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(fusion_dim, expert_hidden),
                    nn.GELU(),
                    nn.Dropout(output_dropout),
                    nn.Linear(expert_hidden, 1),
                )
                for name in EXPERT_NAMES
            }
        )

        final_width = fusion_dim * len(EXPERT_NAMES)
        self.final_projection = nn.Sequential(
            nn.Linear(final_width, fusion_dim * 2),
            nn.GELU(),
            nn.Dropout(output_dropout),
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.LayerNorm(fusion_dim),
        )
        self.final_head = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(output_dropout),
            nn.Linear(fusion_dim, 1),
        )

        router_hidden = max(32, int(config.get("hierarchical_router_hidden", fusion_dim)))
        router_input_width = final_width + len(EXPERT_NAMES)
        self.router = nn.Sequential(
            nn.Linear(router_input_width, router_hidden),
            nn.GELU(),
            nn.Dropout(output_dropout),
            nn.Linear(router_hidden, len(EXPERT_NAMES)),
        )
        self.router_blend_gate = nn.Sequential(
            nn.Linear(fusion_dim, max(8, fusion_dim // 2)),
            nn.GELU(),
            nn.Linear(max(8, fusion_dim // 2), 1),
            nn.Sigmoid(),
        )
        self.output_norm = nn.LayerNorm(fusion_dim)

        raw_prior = config.get(
            "hierarchical_router_prior",
            [0.24, 0.11, 0.11, 0.12, 0.10, 0.10, 0.22],
        )
        prior = torch.tensor(raw_prior, dtype=torch.float32)
        if prior.numel() != len(EXPERT_NAMES) or bool((prior <= 0).any()):
            raise ValueError(
                "model.hierarchical_router_prior must contain seven positive values"
            )
        self.register_buffer("router_prior", prior / prior.sum())

    @staticmethod
    def _directional_sequences(
        refined: dict[str, torch.Tensor], masks: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        directional: dict[str, torch.Tensor] = {}
        for pair, (left, right) in PAIR_MEMBERS.items():
            left_length = masks[f"C_{left}"].shape[1]
            directional[f"S_{pair}_{left}"] = refined[f"S_{pair}"][:, :left_length]
            directional[f"S_{pair}_{right}"] = refined[f"S_{pair}"][:, left_length:]
        return directional

    def _source_sequences(
        self,
        refined: dict[str, torch.Tensor],
        masks: dict[str, torch.Tensor],
        encoded: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        directional = self._directional_sequences(refined, masks)
        pair_names = {
            "L": (("LA", "L"), ("LV", "L")),
            "A": (("LA", "A"), ("AV", "A")),
            "V": (("LV", "V"), ("AV", "V")),
        }
        sequences: dict[str, torch.Tensor] = {}
        for modality in MODALITIES:
            (pair1, source1), (pair2, source2) = pair_names[modality]
            pieces = [
                refined[f"C_{modality}"],
                directional[f"S_{pair1}_{source1}"],
                directional[f"S_{pair2}_{source2}"],
                refined[f"P_{modality}"],
            ]
            if modality == "L" and self.include_raw_language:
                pieces.insert(0, encoded["L"])
            sequences[modality] = self.source_sequence_projection[modality](
                torch.cat(pieces, dim=-1)
            )
        return sequences

    def _directed_language_features(
        self,
        source_sequences: dict[str, torch.Tensor],
        modality_masks: dict[str, torch.Tensor],
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        language = source_sequences["L"]
        for block in self.language_memory:
            language = block(language, modality_masks["L"])

        audio_query = language
        for block in self.audio_cross:
            audio_query = block(
                audio_query,
                modality_masks["L"],
                source_sequences["A"],
                modality_masks["A"],
            )
        for block in self.audio_memory:
            audio_query = block(audio_query, modality_masks["L"])

        vision_query = language
        for block in self.vision_cross:
            vision_query = block(
                vision_query,
                modality_masks["L"],
                source_sequences["V"],
                modality_masks["V"],
            )
        for block in self.vision_memory:
            vision_query = block(vision_query, modality_masks["L"])

        language_summary = masked_mean(language, modality_masks["L"])
        audio_summary = masked_mean(source_sequences["A"], modality_masks["A"])
        vision_summary = masked_mean(source_sequences["V"], modality_masks["V"])
        audio_gate = self.audio_gate(torch.cat([language_summary, audio_summary], dim=1))
        vision_gate = self.vision_gate(torch.cat([language_summary, vision_summary], dim=1))

        audio_to_language = language + audio_gate.unsqueeze(1) * (audio_query - language)
        vision_to_language = language + vision_gate.unsqueeze(1) * (vision_query - language)
        features = {
            "language": language_summary,
            "audio_to_language": masked_mean(audio_to_language, modality_masks["L"]),
            "vision_to_language": masked_mean(vision_to_language, modality_masks["L"]),
        }
        gates = {"A_to_L": audio_gate, "V_to_L": vision_gate}
        return features, gates

    def forward(
        self,
        refined: dict[str, torch.Tensor],
        masks: dict[str, torch.Tensor],
        encoded: dict[str, torch.Tensor],
        modality_masks: dict[str, torch.Tensor],
        pooled_affective: dict[str, torch.Tensor],
        fused: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
    ]:
        source_sequences = self._source_sequences(refined, masks, encoded)
        directed, attractor_gates = self._directed_language_features(
            source_sequences, modality_masks
        )
        raw_features = {
            **directed,
            "global": torch.stack(
                [pooled_affective[f"C_{m}"] for m in MODALITIES], dim=1
            ).mean(dim=1),
            "pair": torch.stack(
                [pooled_affective["S_LA"], pooled_affective["S_LV"], pooled_affective["S_AV"]],
                dim=1,
            ).mean(dim=1),
            "private": torch.stack(
                [pooled_affective[f"P_{m}"] for m in MODALITIES], dim=1
            ).mean(dim=1),
            "fused": fused,
        }
        features = {
            name: self.feature_projections[name](raw_features[name]) for name in EXPERT_NAMES
        }
        predictions = {
            name: self.expert_heads[name](features[name]) for name in EXPERT_NAMES
        }

        feature_stack = torch.stack([features[name] for name in EXPERT_NAMES], dim=1)
        prediction_stack = torch.cat([predictions[name] for name in EXPERT_NAMES], dim=1)
        concatenated = torch.cat([features[name] for name in EXPERT_NAMES], dim=1)
        final_feature = self.final_projection(concatenated)
        base_prediction = self.final_head(final_feature)

        router_input = torch.cat([concatenated, prediction_stack.detach()], dim=1)
        logits = self.router(router_input)
        if self.router_prior_strength != 0.0:
            logits = logits + self.router_prior_strength * torch.log(
                self.router_prior.to(logits).clamp_min(self.epsilon)
            )
        weights = torch.softmax(logits / max(self.router_temperature, self.epsilon), dim=1)
        mixture_prediction = (weights * prediction_stack).sum(dim=1, keepdim=True)
        mixture_feature = (weights.unsqueeze(-1) * feature_stack).sum(dim=1)
        blend = (
            self.router_blend_gate(final_feature) * self.router_blend_scale
        ).clamp(0.0, 1.0)
        regression = base_prediction + blend * (mixture_prediction - base_prediction)
        representation = self.output_norm(final_feature + blend * mixture_feature)
        attractor_gates = {**attractor_gates, "expert_blend": blend}
        return (
            regression,
            representation,
            predictions,
            weights,
            logits,
            features,
            attractor_gates,
        )
