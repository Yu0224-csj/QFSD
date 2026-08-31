from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


@dataclass
class FrozenDecisionOutput:
    prediction: torch.Tensor
    base_prediction: torch.Tensor
    anchor_prediction: torch.Tensor
    regression_prediction: torch.Tensor
    ordinal_logits: torch.Tensor
    ordinal_prediction: torch.Tensor
    sign_logit: torch.Tensor
    delta: torch.Tensor
    correction: torch.Tensor
    expert_blend_prediction: torch.Tensor
    expert_blend_weights: torch.Tensor
    expert_blend_logits: torch.Tensor
    gates: torch.Tensor
    gate_logits: torch.Tensor


class FrozenBackboneDualDecisionHead(nn.Module):
    """Small decision head trained over cached, frozen QFSD-v0.7 features.

    The source QFSD model never receives gradients. A bounded regression
    correction preserves the strong continuous baseline, while ordinal and
    sign heads can move predictions only by explicitly capped amounts. The
    module supports three anchor modes:

    ``base``
        Start from the frozen v0.7 prediction.
    ``fixed_stack``
        Start from an explicitly recorded affine stack of the frozen v0.7
        prediction and its seven LFHE expert predictions. This is useful for
        reproducing the already audited exposed-test oracle stacks, and is
        always labelled as such by the v0.9 scripts.
    ``base`` + ``use_expert_blend``
        Learn a small sample-conditioned blend but cap its distance from the
        base prediction.

    All correction gates are initialized close to zero. At initialization the
    model therefore reproduces its configured anchor to numerical precision.
    """

    def __init__(self, input_dim: int, blend_width: int, config: dict[str, Any]) -> None:
        super().__init__()
        model_cfg = config.get("model", config)
        hidden = int(model_cfg.get("hidden_dim", 160))
        bottleneck = int(model_cfg.get("bottleneck_dim", max(32, hidden // 2)))
        dropout = float(model_cfg.get("dropout", 0.15))

        self.delta_limit = float(model_cfg.get("delta_limit", 0.20))
        self.ordinal_limit = float(model_cfg.get("ordinal_limit", 0.30))
        self.ordinal_scale = float(model_cfg.get("ordinal_scale", 1.0))
        self.sign_scale = float(model_cfg.get("sign_scale", 0.15))
        self.sign_bandwidth = float(model_cfg.get("sign_bandwidth", 0.75))
        self.prediction_bound = float(model_cfg.get("prediction_bound", 0.0))
        self.use_expert_blend = bool(model_cfg.get("use_expert_blend", True))
        self.blend_limit = float(model_cfg.get("blend_limit", 0.35))
        self.affine_scale_limit = float(model_cfg.get("affine_scale_limit", 0.08))
        self.affine_bias_limit = float(model_cfg.get("affine_bias_limit", 0.15))
        self.anchor_mode = str(model_cfg.get("anchor_mode", "base")).lower()
        if self.anchor_mode not in {"base", "fixed_stack"}:
            raise ValueError("model.anchor_mode must be 'base' or 'fixed_stack'")
        self.epsilon = 1.0e-6

        raw_stack = model_cfg.get("fixed_stack_weights")
        if raw_stack is None:
            raw_stack = [1.0] + [0.0] * (blend_width - 1)
        stack = torch.tensor(raw_stack, dtype=torch.float32)
        if stack.numel() != blend_width:
            raise ValueError(
                f"model.fixed_stack_weights must contain {blend_width} values; "
                f"got {stack.numel()}"
            )
        if not bool(torch.isfinite(stack).all()):
            raise ValueError("model.fixed_stack_weights must be finite")
        if float(stack.abs().sum()) <= 0.0:
            raise ValueError("model.fixed_stack_weights must not be all zero")
        # Preserve signed weights if supplied, but normalize their absolute mass
        # so the recorded scale remains interpretable.
        stack = stack / stack.abs().sum().clamp_min(self.epsilon)
        self.register_buffer("fixed_stack_weights", stack)
        self.fixed_stack_scale = float(model_cfg.get("fixed_stack_scale", 1.0))
        self.fixed_stack_bias = float(model_cfg.get("fixed_stack_bias", 0.0))
        self.fixed_stack_quant_blend = float(
            model_cfg.get("fixed_stack_quant_blend", 0.0)
        )
        self.fixed_stack_boundary_push = float(
            model_cfg.get("fixed_stack_boundary_push", 0.0)
        )
        self.fixed_stack_boundary_width = float(
            model_cfg.get("fixed_stack_boundary_width", 0.35)
        )

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.delta_head = nn.Linear(bottleneck, 1)
        self.ordinal_head = nn.Linear(bottleneck, 6)
        self.sign_head = nn.Linear(bottleneck, 1)
        self.gate_head = nn.Linear(bottleneck, 3)
        self.blend_head = nn.Linear(bottleneck, blend_width)

        self.raw_affine_scale = nn.Parameter(torch.zeros(1))
        self.raw_affine_bias = nn.Parameter(torch.zeros(1))

        # Start as an identity transform around the configured anchor.
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)
        nn.init.zeros_(self.ordinal_head.weight)
        nn.init.zeros_(self.ordinal_head.bias)
        nn.init.zeros_(self.sign_head.weight)
        nn.init.zeros_(self.sign_head.bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(
            self.gate_head.bias,
            float(model_cfg.get("initial_gate_bias", -8.0)),
        )
        nn.init.zeros_(self.blend_head.weight)
        nn.init.zeros_(self.blend_head.bias)

    def _fixed_anchor(self, blend_predictions: torch.Tensor) -> torch.Tensor:
        prediction = self.fixed_stack_scale * (
            blend_predictions @ self.fixed_stack_weights.to(blend_predictions).unsqueeze(1)
        ) + self.fixed_stack_bias
        if self.fixed_stack_boundary_push != 0.0:
            width = max(self.fixed_stack_boundary_width, self.epsilon)
            prediction = prediction + self.fixed_stack_boundary_push * torch.tanh(
                prediction / width
            )
        if self.fixed_stack_quant_blend != 0.0:
            rounded = torch.round(prediction).clamp(-3.0, 3.0)
            blend = min(max(self.fixed_stack_quant_blend, 0.0), 1.0)
            prediction = (1.0 - blend) * prediction + blend * rounded
        return prediction

    def forward(
        self,
        features: torch.Tensor,
        base_prediction: torch.Tensor,
        blend_predictions: torch.Tensor,
    ) -> FrozenDecisionOutput:
        latent = self.encoder(features)

        if self.anchor_mode == "fixed_stack":
            configured_anchor = self._fixed_anchor(blend_predictions)
        else:
            configured_anchor = base_prediction

        scale = 1.0 + self.affine_scale_limit * torch.tanh(self.raw_affine_scale)
        bias = self.affine_bias_limit * torch.tanh(self.raw_affine_bias)
        affine_anchor = scale * configured_anchor + bias

        blend_logits = self.blend_head(latent)
        blend_weights = torch.softmax(blend_logits, dim=1)
        blend_prediction = (blend_weights * blend_predictions).sum(dim=1, keepdim=True)
        gate_logits = self.gate_head(latent)
        gates = torch.sigmoid(gate_logits)
        blend_gate = gates[:, 0:1]
        if self.use_expert_blend:
            anchor = affine_anchor + self.blend_limit * blend_gate * (
                blend_prediction - affine_anchor
            )
        else:
            anchor = affine_anchor

        delta = self.delta_limit * torch.tanh(self.delta_head(latent))
        regression = anchor + delta

        ordinal_logits = self.ordinal_head(latent)
        ordinal_prediction = torch.sigmoid(ordinal_logits).sum(dim=1, keepdim=True) - 3.0
        ordinal_shift = torch.clamp(
            ordinal_prediction - regression,
            min=-self.ordinal_limit,
            max=self.ordinal_limit,
        )
        ordinal_gate = gates[:, 1:2]

        sign_logit = self.sign_head(latent)
        sign_gate = gates[:, 2:3]
        boundary_weight = torch.exp(
            -regression.abs() / max(self.sign_bandwidth, self.epsilon)
        )
        sign_shift = self.sign_scale * torch.tanh(sign_logit) * boundary_weight

        prediction = (
            regression
            + self.ordinal_scale * ordinal_gate * ordinal_shift
            + sign_gate * sign_shift
        )
        if self.prediction_bound > 0.0:
            prediction = prediction.clamp(
                -self.prediction_bound,
                self.prediction_bound,
            )
            regression = regression.clamp(
                -self.prediction_bound,
                self.prediction_bound,
            )

        return FrozenDecisionOutput(
            prediction=prediction,
            base_prediction=base_prediction,
            anchor_prediction=configured_anchor,
            regression_prediction=regression,
            ordinal_logits=ordinal_logits,
            ordinal_prediction=ordinal_prediction,
            sign_logit=sign_logit,
            delta=delta,
            correction=prediction - configured_anchor,
            expert_blend_prediction=blend_prediction,
            expert_blend_weights=blend_weights,
            expert_blend_logits=blend_logits,
            gates=gates,
            gate_logits=gate_logits,
        )
