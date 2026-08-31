from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .attention import CrossAttentionBlock, SelfAttentionBlock
from .factorization import MODALITIES, PAIR_MEMBERS
from .ops import masked_mean


# Keep the same public ordering used by the v0.7 diagnostic tooling.  The
# semantics differ in v0.8: ``language`` is the null/base action and every
# other entry is a candidate obtained by adding one complementary residual to
# the language baseline.
CRE_EXPERT_NAMES = (
    "language",
    "audio_to_language",
    "vision_to_language",
    "global",
    "pair",
    "private",
    "fused",
)
CRE_RESIDUAL_NAMES = CRE_EXPERT_NAMES[1:]


class ComplementaryResidualExperts(nn.Module):
    """Language baseline plus sparse, utility-routed complementary residuals.

    v0.7 trained seven branches to reproduce the complete sentiment label.
    Their predictions consequently became almost perfectly correlated and the
    router converged to a near-uniform distribution.  This module changes the
    functional contract:

    * the language branch predicts the complete sentiment target;
    * every other branch predicts only a correction to the detached language
      baseline;
    * the router chooses among the *candidate corrected predictions*, with the
      unmodified language prediction included as a null action;
    * sparse top-k routing is used in the forward pass, while a straight-
      through estimator preserves gradients to all utility logits.

    The branch-error targets used to supervise the router are constructed in
    :class:`qfsd.losses.objective.QFSDObjective`; no labels are consumed by this
    module during inference.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        hidden = int(config["hidden_dim"])
        fusion_dim = int(config.get("fusion_dim", hidden))
        heads = int(config.get("cre_num_heads", config.get("lfhe_num_heads", config.get("num_heads", 4))))
        if hidden % heads != 0:
            raise ValueError("model.hidden_dim must be divisible by model.cre_num_heads")
        ffn_dim = int(config.get("cre_ffn_dim", config.get("lfhe_ffn_dim", max(hidden * 2, 64))))
        attention_dropout = float(
            config.get("cre_attention_dropout", config.get("attention_dropout", 0.1))
        )
        output_dropout = float(config.get("output_dropout", 0.2))
        layers = max(1, int(config.get("cre_layers", config.get("lfhe_layers", 1))))

        self.hidden = hidden
        self.fusion_dim = fusion_dim
        self.include_raw_language = bool(config.get("cre_include_raw_language", True))
        self.router_temperature = float(config.get("cre_router_temperature", 0.35))
        self.router_context_scale = float(config.get("cre_router_context_scale", 0.20))
        self.router_prior_strength = float(config.get("cre_router_prior_strength", 0.0))
        self.top_k = int(config.get("cre_top_k", 2))
        self.straight_through_topk = bool(config.get("cre_straight_through_topk", True))
        self.residual_limit = float(config.get("cre_residual_limit", 1.25))
        self.correction_scale = float(config.get("cre_correction_scale", 1.0))
        self.epsilon = float(config.get("cre_epsilon", 1.0e-6))

        enabled = config.get("cre_enabled_experts", list(CRE_EXPERT_NAMES))
        if not isinstance(enabled, (list, tuple)):
            raise TypeError("model.cre_enabled_experts must be a list")
        enabled = [str(name) for name in enabled]
        if "language" not in enabled:
            enabled.insert(0, "language")
        unknown = sorted(set(enabled) - set(CRE_EXPERT_NAMES))
        if unknown:
            raise ValueError(f"Unknown CRE experts: {unknown}")
        enabled_mask = torch.tensor(
            [name in enabled for name in CRE_EXPERT_NAMES], dtype=torch.bool
        )
        self.register_buffer("enabled_mask", enabled_mask)

        raw_prior = config.get("cre_router_prior", [1.0] * len(CRE_EXPERT_NAMES))
        prior = torch.tensor(raw_prior, dtype=torch.float32)
        if prior.numel() != len(CRE_EXPERT_NAMES) or bool((prior <= 0).any()):
            raise ValueError("model.cre_router_prior must contain seven positive values")
        prior = prior / prior.sum()
        self.register_buffer("router_prior", prior)

        raw_scales = config.get("cre_residual_scales", {})
        if not isinstance(raw_scales, dict):
            raise TypeError("model.cre_residual_scales must be a mapping")
        residual_scales = torch.tensor(
            [float(raw_scales.get(name, 1.0)) for name in CRE_RESIDUAL_NAMES],
            dtype=torch.float32,
        )
        self.register_buffer("residual_scales", residual_scales)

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
            [SelfAttentionBlock(hidden, heads, ffn_dim, attention_dropout) for _ in range(layers)]
        )
        self.audio_cross = nn.ModuleList(
            [CrossAttentionBlock(hidden, heads, ffn_dim, attention_dropout) for _ in range(layers)]
        )
        self.vision_cross = nn.ModuleList(
            [CrossAttentionBlock(hidden, heads, ffn_dim, attention_dropout) for _ in range(layers)]
        )
        self.audio_memory = nn.ModuleList(
            [SelfAttentionBlock(hidden, heads, ffn_dim, attention_dropout) for _ in range(layers)]
        )
        self.vision_memory = nn.ModuleList(
            [SelfAttentionBlock(hidden, heads, ffn_dim, attention_dropout) for _ in range(layers)]
        )

        gate_hidden = max(8, hidden // 2)
        self.audio_gate_logits = nn.Sequential(
            nn.Linear(hidden * 2, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, 1),
        )
        self.vision_gate_logits = nn.Sequential(
            nn.Linear(hidden * 2, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, 1),
        )

        self.feature_projections = nn.ModuleDict()
        for name in CRE_EXPERT_NAMES:
            input_dim = fusion_dim if name == "fused" else hidden
            self.feature_projections[name] = nn.Sequential(
                nn.Linear(input_dim, fusion_dim),
                nn.GELU(),
                nn.LayerNorm(fusion_dim),
                nn.Dropout(output_dropout),
            )

        base_hidden = max(16, fusion_dim // 2)
        self.language_head = nn.Sequential(
            nn.Linear(fusion_dim, base_hidden),
            nn.GELU(),
            nn.Dropout(output_dropout),
            nn.Linear(base_hidden, 1),
        )

        # Each residual head receives branch content, the language anchor, the
        # signed difference and an element-wise interaction.  Using the
        # difference explicitly prevents a branch from becoming a second copy
        # of the language predictor.
        residual_input_width = fusion_dim * 4
        residual_hidden = max(32, fusion_dim)
        self.residual_heads = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(residual_input_width, residual_hidden),
                    nn.GELU(),
                    nn.Dropout(output_dropout),
                    nn.Linear(residual_hidden, max(16, fusion_dim // 2)),
                    nn.GELU(),
                    nn.Linear(max(16, fusion_dim // 2), 1),
                )
                for name in CRE_RESIDUAL_NAMES
            }
        )

        # Utility scoring is branch-local.  A small global context term is
        # optional and deliberately down-scaled to avoid the high-entropy,
        # nearly uniform router observed in v0.7.
        language_utility_width = fusion_dim + 1
        residual_utility_width = residual_input_width + 3
        utility_hidden = max(24, fusion_dim // 2)
        self.utility_scorers = nn.ModuleDict(
            {
                "language": nn.Sequential(
                    nn.Linear(language_utility_width, utility_hidden),
                    nn.GELU(),
                    nn.Linear(utility_hidden, 1),
                ),
                **{
                    name: nn.Sequential(
                        nn.Linear(residual_utility_width, utility_hidden),
                        nn.GELU(),
                        nn.Linear(utility_hidden, 1),
                    )
                    for name in CRE_RESIDUAL_NAMES
                },
            }
        )
        final_width = fusion_dim * len(CRE_EXPERT_NAMES)
        self.context_router = nn.Sequential(
            nn.Linear(final_width, max(32, fusion_dim)),
            nn.GELU(),
            nn.Dropout(output_dropout),
            nn.Linear(max(32, fusion_dim), len(CRE_EXPERT_NAMES)),
        )
        self.output_norm = nn.LayerNorm(fusion_dim)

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

        audio_gate_logit = self.audio_gate_logits(
            torch.cat([language_summary, audio_summary], dim=1)
        )
        vision_gate_logit = self.vision_gate_logits(
            torch.cat([language_summary, vision_summary], dim=1)
        )
        audio_gate = torch.sigmoid(audio_gate_logit)
        vision_gate = torch.sigmoid(vision_gate_logit)

        audio_to_language = language + audio_gate.unsqueeze(1) * (audio_query - language)
        vision_to_language = language + vision_gate.unsqueeze(1) * (vision_query - language)
        features = {
            "language": language_summary,
            "audio_to_language": masked_mean(audio_to_language, modality_masks["L"]),
            "vision_to_language": masked_mean(vision_to_language, modality_masks["L"]),
        }
        gates = {
            "A_to_L": audio_gate,
            "V_to_L": vision_gate,
            "A_to_L_logit": audio_gate_logit,
            "V_to_L_logit": vision_gate_logit,
        }
        return features, gates

    def _residual_input(
        self, language: torch.Tensor, branch: torch.Tensor
    ) -> torch.Tensor:
        return torch.cat(
            [branch, language, branch - language, branch * language], dim=1
        )

    def _sparse_weights(self, logits: torch.Tensor) -> torch.Tensor:
        temperature = max(self.router_temperature, self.epsilon)
        soft = torch.softmax(logits / temperature, dim=1)
        enabled_count = int(self.enabled_mask.sum().item())
        top_k = self.top_k
        if top_k <= 0 or top_k >= enabled_count:
            return soft
        top_k = max(1, min(top_k, enabled_count))
        indices = torch.topk(soft, k=top_k, dim=1).indices
        mask = torch.zeros_like(soft).scatter_(1, indices, 1.0)
        hard = soft * mask
        hard = hard / hard.sum(dim=1, keepdim=True).clamp_min(self.epsilon)
        if self.training and self.straight_through_topk:
            return hard.detach() - soft.detach() + soft
        return hard

    def forward(
        self,
        refined: dict[str, torch.Tensor],
        masks: dict[str, torch.Tensor],
        encoded: dict[str, torch.Tensor],
        modality_masks: dict[str, torch.Tensor],
        pooled_affective: dict[str, torch.Tensor],
        fused: torch.Tensor,
        active: bool = True,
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
            name: self.feature_projections[name](raw_features[name])
            for name in CRE_EXPERT_NAMES
        }

        language_feature = features["language"]
        language_prediction = self.language_head(language_feature)
        candidate_predictions: dict[str, torch.Tensor] = {
            "language": language_prediction
        }
        residual_inputs: dict[str, torch.Tensor] = {}
        residual_deltas: dict[str, torch.Tensor] = {}
        for index, name in enumerate(CRE_RESIDUAL_NAMES):
            residual_input = self._residual_input(language_feature, features[name])
            residual_inputs[name] = residual_input
            raw_delta = self.residual_heads[name](residual_input)
            if self.residual_limit > 0.0:
                limit = self.residual_limit
                raw_delta = limit * torch.tanh(raw_delta / limit)
            delta = self.residual_scales[index].to(raw_delta) * raw_delta
            residual_deltas[name] = delta
            candidate_predictions[name] = language_prediction + delta

        utility_logits = []
        utility_logits.append(
            self.utility_scorers["language"](
                torch.cat([language_feature, language_prediction.detach()], dim=1)
            )
        )
        for name in CRE_RESIDUAL_NAMES:
            delta = residual_deltas[name]
            candidate = candidate_predictions[name]
            scorer_input = torch.cat(
                [
                    residual_inputs[name],
                    language_prediction.detach(),
                    delta.detach(),
                    candidate.detach(),
                ],
                dim=1,
            )
            utility_logits.append(self.utility_scorers[name](scorer_input))
        logits = torch.cat(utility_logits, dim=1)

        if self.router_context_scale != 0.0:
            concatenated = torch.cat(
                [features[name] for name in CRE_EXPERT_NAMES], dim=1
            )
            logits = logits + self.router_context_scale * self.context_router(concatenated)
        if self.router_prior_strength != 0.0:
            logits = logits + self.router_prior_strength * torch.log(
                self.router_prior.to(logits).clamp_min(self.epsilon)
            )
        logits = logits.masked_fill(~self.enabled_mask.unsqueeze(0), -1.0e4)
        routed_weights = self._sparse_weights(logits)

        candidate_stack = torch.cat(
            [candidate_predictions[name] for name in CRE_EXPERT_NAMES], dim=1
        )
        feature_stack = torch.stack(
            [features[name] for name in CRE_EXPERT_NAMES], dim=1
        )
        if active:
            weights_for_prediction = routed_weights
        else:
            weights_for_prediction = torch.zeros_like(routed_weights)
            weights_for_prediction[:, 0] = 1.0
        regression = (
            weights_for_prediction * candidate_stack
        ).sum(dim=1, keepdim=True)
        if self.correction_scale != 1.0:
            regression = language_prediction + self.correction_scale * (
                regression - language_prediction
            )
        representation = self.output_norm(
            (weights_for_prediction.unsqueeze(-1) * feature_stack).sum(dim=1)
        )
        # Reuse the generic LFHE export fields.  Candidate predictions are
        # intentionally exported so the utility of every correction can be
        # audited after training.
        attractor_gates = {
            **attractor_gates,
            "expert_blend": 1.0 - weights_for_prediction[:, :1],
        }
        return (
            regression,
            representation,
            candidate_predictions,
            routed_weights,
            logits,
            features,
            attractor_gates,
        )
