from __future__ import annotations

from typing import Any

import torch
from torch import nn

from qfsd.types import MultimodalBatch, QFSDOutput

from .encoders import TemporalFeatureEncoder, TextBackbone
from .factorization import MODALITIES, PAIR_MEMBERS, QuadFactorizer
from .cre import ComplementaryResidualExperts
from .lfhe import LanguageFocusedHierarchicalExperts
from .mbsa import ModalityBalancedSharedAdmission
from .ngrf import NuisanceGuidedReliabilityFusion
from .ops import masked_mean
from .sai import AFFECTIVE_NAMES, StructuredAffectiveInteraction


class QFSDModel(nn.Module):
    def __init__(self, config: dict[str, Any], feature_dims: dict[str, int]) -> None:
        super().__init__()
        self.config = config
        model_cfg = config["model"] if "model" in config else config
        self.model_cfg = model_cfg
        self.enable_mbsa = bool(model_cfg.get("enable_mbsa", True))
        self.enable_sai = bool(model_cfg.get("enable_sai", True))
        self.enable_ngrf = bool(model_cfg.get("enable_ngrf", True))
        self.fusion_weight_mode = model_cfg.get("fusion_weight_mode", "content_trust")
        self.enable_multitask_heads = bool(model_cfg.get("enable_multitask_heads", False))
        self.prediction_mode = str(model_cfg.get("prediction_mode", "plain"))
        self.ordinal_blend = float(model_cfg.get("ordinal_blend", 0.0))
        self.ordinal_temperature = float(model_cfg.get("ordinal_temperature", 1.0))
        self.binary_correction_scale = float(model_cfg.get("binary_correction_scale", 0.0))
        self.binary_correction_bandwidth = float(
            model_cfg.get("binary_correction_bandwidth", 0.75)
        )
        self.prediction_bound = float(model_cfg.get("prediction_bound", 0.0))
        self.language_delta_scale = float(model_cfg.get("language_delta_scale", 1.0))
        loss_cfg = config.get("loss", {})
        self.need_modality_predictions = (
            self.prediction_mode == "language_residual"
            or float(loss_cfg.get("lambda_modality", 0.0)) > 0.0
            or float(loss_cfg.get("lambda_trust", 0.0)) > 0.0
            or float(loss_cfg.get("lambda_language_base", 0.0)) > 0.0
        )
        self.need_group_predictions = float(loss_cfg.get("lambda_group", 0.0)) > 0.0
        self.need_factor_supervisor = float(loss_cfg.get("lambda_sup", 0.0)) > 0.0
        hidden = int(model_cfg["hidden_dim"])
        fusion_dim = int(model_cfg.get("fusion_dim", hidden))
        self.hidden_dim = hidden
        self.fusion_dim = fusion_dim

        self.text_encoder = TextBackbone(model_cfg, int(feature_dims["L"]))
        self.audio_encoder = TemporalFeatureEncoder(int(feature_dims["A"]), model_cfg, modality="A")
        self.vision_encoder = TemporalFeatureEncoder(int(feature_dims["V"]), model_cfg, modality="V")
        self.factorizer = QuadFactorizer(model_cfg)
        self.mbsa = ModalityBalancedSharedAdmission(model_cfg)
        self.sai = StructuredAffectiveInteraction(model_cfg)
        self.ngrf = NuisanceGuidedReliabilityFusion(model_cfg)
        if self.prediction_mode == "hierarchical_experts":
            self.hierarchical_experts = LanguageFocusedHierarchicalExperts(model_cfg)
        elif self.prediction_mode == "complementary_residual_experts":
            self.hierarchical_experts = ComplementaryResidualExperts(model_cfg)
        else:
            self.hierarchical_experts = None

        aux_hidden = max(8, hidden // 2)
        self.auxiliary_heads = nn.ModuleDict(
            {
                name: nn.Sequential(nn.Linear(hidden, aux_hidden), nn.GELU(), nn.Linear(aux_hidden, 1))
                for name in AFFECTIVE_NAMES
            }
        )

        # Each modality summary contains C, P and the two source-specific pair views.
        self.modality_summary_projections = nn.ModuleDict(
            {
                m: nn.Sequential(
                    nn.Linear(hidden * 4, hidden),
                    nn.GELU(),
                    nn.LayerNorm(hidden),
                    nn.Dropout(float(model_cfg.get("factor_dropout", 0.1))),
                )
                for m in MODALITIES
            }
        )
        self.modality_heads = nn.ModuleDict(
            {
                m: nn.Sequential(nn.Linear(hidden, aux_hidden), nn.GELU(), nn.Linear(aux_hidden, 1))
                for m in MODALITIES
            }
        )
        self.group_heads = nn.ModuleDict(
            {
                group: nn.Sequential(
                    nn.Linear(hidden, aux_hidden), nn.GELU(), nn.Linear(aux_hidden, 1)
                )
                for group in ("global", "pair", "private")
            }
        )
        self.factor_type_supervisor = nn.Sequential(
            nn.Linear(hidden, aux_hidden),
            nn.GELU(),
            nn.Dropout(float(model_cfg.get("factor_dropout", 0.1))),
            nn.Linear(aux_hidden, 4),
        )

        output_dropout = float(model_cfg.get("output_dropout", 0.1))
        self.plain_task_head = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(output_dropout),
            nn.Linear(fusion_dim, 1),
        )
        self.language_anchor_projection = nn.Sequential(
            nn.Linear(hidden, fusion_dim), nn.GELU(), nn.LayerNorm(fusion_dim)
        )
        self.language_anchor_head = nn.Sequential(
            nn.Linear(hidden, aux_hidden), nn.GELU(), nn.Dropout(output_dropout), nn.Linear(aux_hidden, 1)
        )
        self.language_gate = nn.Sequential(
            nn.Linear(fusion_dim * 2, max(8, fusion_dim // 2)),
            nn.GELU(),
            nn.Linear(max(8, fusion_dim // 2), 1),
            nn.Sigmoid(),
        )
        self.delta_head = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.GELU(),
            nn.Dropout(output_dropout),
            nn.Linear(fusion_dim, 1),
        )
        self.prediction_feature_norm = nn.LayerNorm(fusion_dim)
        self.ordinal_head = nn.Linear(fusion_dim, 6)
        self.binary_head = nn.Linear(fusion_dim, 1)

        corruption_prob = model_cfg.get("training_corruption_prob", {})
        self.training_corruption_prob = {
            m: float(corruption_prob.get(m, 0.0)) if isinstance(corruption_prob, dict) else float(corruption_prob)
            for m in MODALITIES
        }
        self.training_corruption_noise_std = float(
            model_cfg.get("training_corruption_noise_std", 0.10)
        )
        self.training_corruption_feature_dropout = float(
            model_cfg.get("training_corruption_feature_dropout", 0.10)
        )

    def _encode(self, batch: MultimodalBatch) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        h_l, m_l = self.text_encoder(batch.text, batch.text_mask)
        h_a, m_a = self.audio_encoder(batch.audio, batch.audio_mask)
        h_v, m_v = self.vision_encoder(batch.vision, batch.vision_mask)
        encoded = {"L": h_l, "A": h_a, "V": h_v}
        masks = {"L": m_l, "A": m_a, "V": m_v}
        return self._maybe_corrupt(encoded), masks

    def _maybe_corrupt(self, encoded: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if not self.training or max(self.training_corruption_prob.values()) <= 0.0:
            return encoded
        out: dict[str, torch.Tensor] = {}
        feature_dropout = self.training_corruption_feature_dropout
        for modality, x in encoded.items():
            probability = self.training_corruption_prob[modality]
            if probability <= 0.0:
                out[modality] = x
                continue
            selected = (torch.rand(x.shape[0], 1, 1, device=x.device) < probability).to(x.dtype)
            if feature_dropout > 0:
                keep = (torch.rand_like(x) >= feature_dropout).to(x.dtype)
                dropped = x * keep / max(1.0e-6, 1.0 - feature_dropout)
            else:
                dropped = x
            noisy = dropped + self.training_corruption_noise_std * torch.randn_like(x)
            out[modality] = x * (1.0 - selected) + noisy * selected
        return out

    @staticmethod
    def _pool_refined(
        refined: dict[str, torch.Tensor], masks: dict[str, torch.Tensor]
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        pooled: dict[str, torch.Tensor] = {}
        directional: dict[str, torch.Tensor] = {}
        for name in AFFECTIVE_NAMES:
            if name.startswith("S_"):
                pair = name.split("_", 1)[1]
                m, n = PAIR_MEMBERS[pair]
                len_m = masks[f"C_{m}"].shape[1]
                m_segment = refined[name][:, :len_m]
                n_segment = refined[name][:, len_m:]
                m_pooled = masked_mean(m_segment, masks[f"C_{m}"])
                n_pooled = masked_mean(n_segment, masks[f"C_{n}"])
                directional[f"S_{pair}_{m}"] = m_pooled
                directional[f"S_{pair}_{n}"] = n_pooled
                pooled[name] = 0.5 * (m_pooled + n_pooled)
            else:
                pooled[name] = masked_mean(refined[name], masks[name])
        return pooled, directional

    @staticmethod
    def _group_summaries(pooled: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            "global": torch.stack([pooled[f"C_{m}"] for m in MODALITIES], dim=1).mean(dim=1),
            "pair": torch.stack(
                [pooled["S_LA"], pooled["S_LV"], pooled["S_AV"]], dim=1
            ).mean(dim=1),
            "private": torch.stack([pooled[f"P_{m}"] for m in MODALITIES], dim=1).mean(dim=1),
        }

    def _modality_summaries(
        self,
        pooled: dict[str, torch.Tensor],
        directional: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        pair_names = {
            "L": (("LA", "L"), ("LV", "L")),
            "A": (("LA", "A"), ("AV", "A")),
            "V": (("LV", "V"), ("AV", "V")),
        }
        summaries: dict[str, torch.Tensor] = {}
        for m in MODALITIES:
            (p1, s1), (p2, s2) = pair_names[m]
            concatenated = torch.cat(
                [
                    pooled[f"C_{m}"],
                    directional[f"S_{p1}_{s1}"],
                    directional[f"S_{p2}_{s2}"],
                    pooled[f"P_{m}"],
                ],
                dim=1,
            )
            summaries[m] = self.modality_summary_projections[m](concatenated)
        return summaries

    def _prediction_heads(
        self,
        fused: torch.Tensor,
        modality_summaries: dict[str, torch.Tensor] | None,
        hierarchical_result: tuple[
            torch.Tensor,
            torch.Tensor,
            dict[str, torch.Tensor],
            torch.Tensor,
            torch.Tensor,
            dict[str, torch.Tensor],
            dict[str, torch.Tensor],
        ] | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
        dict[str, torch.Tensor],
        torch.Tensor | None,
        torch.Tensor | None,
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
    ]:
        language_summary = None if modality_summaries is None else modality_summaries["L"]
        expert_predictions: dict[str, torch.Tensor] = {}
        expert_weights: torch.Tensor | None = None
        expert_router_logits: torch.Tensor | None = None
        expert_features: dict[str, torch.Tensor] = {}
        attractor_gates: dict[str, torch.Tensor] = {}

        if self.prediction_mode == "plain":
            prediction_features = self.prediction_feature_norm(fused)
            regression = self.plain_task_head(prediction_features)
            language_base_output: torch.Tensor | None = None
        elif self.prediction_mode == "language_residual":
            if language_summary is None:
                raise RuntimeError("language_residual prediction requires modality summaries")
            language_anchor = self.language_anchor_projection(language_summary)
            language_base = self.language_anchor_head(language_summary)
            gate = self.language_gate(torch.cat([fused, language_anchor], dim=1))
            anchored = self.prediction_feature_norm(fused + gate * language_anchor)
            delta = self.delta_head(torch.cat([anchored, language_anchor], dim=1))
            regression = language_base + self.language_delta_scale * delta
            prediction_features = anchored
            language_base_output = language_base
        elif self.prediction_mode in {
            "hierarchical_experts",
            "complementary_residual_experts",
        }:
            if hierarchical_result is None:
                raise RuntimeError(
                    f"{self.prediction_mode} prediction requires an expert result"
                )
            (
                regression,
                prediction_features,
                expert_predictions,
                expert_weights,
                expert_router_logits,
                expert_features,
                attractor_gates,
            ) = hierarchical_result
            language_base_output = expert_predictions["language"]
        else:
            raise ValueError(f"Unsupported model.prediction_mode: {self.prediction_mode}")

        if self.enable_multitask_heads:
            ordinal_logits = self.ordinal_head(prediction_features)
            ordinal_prediction = (
                torch.sigmoid(
                    ordinal_logits / max(self.ordinal_temperature, 1.0e-6)
                ).sum(dim=1, keepdim=True)
                - 3.0
            )
            binary_logit = self.binary_head(prediction_features)
            blend = min(max(self.ordinal_blend, 0.0), 1.0)
            prediction = (1.0 - blend) * regression + blend * ordinal_prediction
            if self.binary_correction_scale > 0.0:
                bandwidth = max(self.binary_correction_bandwidth, 1.0e-4)
                near_boundary = torch.exp(-prediction.abs() / bandwidth)
                prediction = prediction + (
                    self.binary_correction_scale
                    * torch.tanh(binary_logit)
                    * near_boundary
                )
        else:
            ordinal_logits = None
            ordinal_prediction = None
            binary_logit = None
            prediction = regression

        if self.prediction_bound > 0.0:
            bound = self.prediction_bound
            prediction = bound * torch.tanh(prediction / bound)
            regression = bound * torch.tanh(regression / bound)

        return (
            prediction,
            regression,
            ordinal_logits,
            ordinal_prediction,
            binary_logit,
            language_base_output,
            prediction_features,
            expert_predictions,
            expert_weights,
            expert_router_logits,
            expert_features,
            attractor_gates,
        )

    def forward(self, batch: MultimodalBatch, calibration_active: bool = True) -> QFSDOutput:
        encoded, modality_masks = self._encode(batch)
        factorized = self.factorizer(encoded, modality_masks)

        pooled_global = {
            m: masked_mean(factorized.factors[f"C_{m}"], modality_masks[m]) for m in MODALITIES
        }
        mbsa_weights, mbsa_loss = self.mbsa(
            pooled_global, active=calibration_active and self.enable_mbsa
        )
        if self.enable_sai:
            refined = self.sai(factorized.factors, factorized.masks, mbsa_weights)
        else:
            refined = self.sai.refine_only(factorized.factors, factorized.masks)
        pooled_affective, pooled_directional = self._pool_refined(refined, factorized.masks)
        pooled_nuisance = {
            m: masked_mean(factorized.factors[f"N_{m}"], modality_masks[m]) for m in MODALITIES
        }
        factor_type_logits: dict[str, torch.Tensor] = {}
        if self.need_factor_supervisor:
            raw_factor_summaries: dict[str, torch.Tensor] = {}
            for m in MODALITIES:
                raw_factor_summaries[f"C_{m}"] = pooled_global[m]
                raw_factor_summaries[f"P_{m}"] = masked_mean(
                    factorized.factors[f"P_{m}"], modality_masks[m]
                )
                raw_factor_summaries[f"N_{m}"] = pooled_nuisance[m]
            for pair, (m, n) in PAIR_MEMBERS.items():
                m_view, n_view = factorized.directional_pairs[pair]
                raw_factor_summaries[f"S_{pair}"] = 0.5 * (
                    masked_mean(m_view, modality_masks[m])
                    + masked_mean(n_view, modality_masks[n])
                )
            factor_type_logits = {
                name: self.factor_type_supervisor(summary)
                for name, summary in raw_factor_summaries.items()
            }

        modality_summaries = (
            self._modality_summaries(pooled_affective, pooled_directional)
            if self.need_modality_predictions
            else None
        )
        modality_predictions = (
            {m: self.modality_heads[m](modality_summaries[m]) for m in MODALITIES}
            if modality_summaries is not None
            else {}
        )
        group_predictions: dict[str, torch.Tensor] = {}
        if self.need_group_predictions:
            group_summaries = self._group_summaries(pooled_affective)
            group_predictions = {
                group: self.group_heads[group](summary)
                for group, summary in group_summaries.items()
            }

        weight_mode = self.fusion_weight_mode
        if not self.enable_ngrf and weight_mode == "content_trust":
            weight_mode = "content_only"
        fused, factor_weights, trust, trust_logits, _, fusion_balance = self.ngrf(
            pooled_affective,
            pooled_nuisance,
            active=calibration_active and self.enable_ngrf,
            weight_mode=weight_mode,
        )
        hierarchical_result = None
        if self.prediction_mode in {
            "hierarchical_experts",
            "complementary_residual_experts",
        }:
            if self.hierarchical_experts is None:
                raise RuntimeError("Expert module was not initialized")
            expert_kwargs = dict(
                refined=refined,
                masks=factorized.masks,
                encoded=encoded,
                modality_masks=modality_masks,
                pooled_affective=pooled_affective,
                fused=fused,
            )
            if self.prediction_mode == "complementary_residual_experts":
                expert_kwargs["active"] = calibration_active
            hierarchical_result = self.hierarchical_experts(**expert_kwargs)
        (
            prediction,
            regression_prediction,
            ordinal_logits,
            ordinal_prediction,
            binary_logit,
            language_base,
            prediction_features,
            expert_predictions,
            expert_weights,
            expert_router_logits,
            expert_features,
            attractor_gates,
        ) = self._prediction_heads(
            fused,
            modality_summaries,
            hierarchical_result=hierarchical_result,
        )
        aux = {
            name: self.auxiliary_heads[name](pooled_affective[name]) for name in AFFECTIVE_NAMES
        }

        return QFSDOutput(
            prediction=prediction,
            regression_prediction=regression_prediction,
            ordinal_logits=ordinal_logits,
            ordinal_prediction=ordinal_prediction,
            binary_logit=binary_logit,
            language_base_prediction=language_base,
            final_representation=prediction_features,
            factor_weights=factor_weights,
            factor_names=AFFECTIVE_NAMES,
            trust=trust,
            trust_logits=trust_logits,
            mbsa_weights=mbsa_weights,
            mbsa_balance_loss=mbsa_loss,
            fusion_balance_loss=fusion_balance,
            raw_factors=factorized.factors,
            raw_masks=factorized.masks,
            directional_pairs=factorized.directional_pairs,
            refined_factors=refined,
            pooled_factors={
                **pooled_affective,
                **{f"N_{m}": pooled_nuisance[m] for m in MODALITIES},
            },
            pooled_directional_factors=pooled_directional,
            group_predictions=group_predictions,
            modality_predictions=modality_predictions,
            expert_predictions=expert_predictions,
            expert_weights=expert_weights,
            expert_router_logits=expert_router_logits,
            expert_features=expert_features,
            attractor_gates=attractor_gates,
            factor_type_logits=factor_type_logits,
            reconstructions=factorized.reconstructions,
            auxiliary_predictions=aux,
            encoded_modalities=encoded,
            modality_masks=modality_masks,
        )
