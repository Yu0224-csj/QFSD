from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .attention import CrossAttentionBlock, SelfAttentionBlock
from .factorization import MODALITIES, PAIR_MEMBERS
from .ops import concat_sequences


AFFECTIVE_NAMES = (
    "C_L",
    "C_A",
    "C_V",
    "S_LA",
    "S_LV",
    "S_AV",
    "P_L",
    "P_A",
    "P_V",
)


def factor_type(name: str) -> str:
    return name.split("_", 1)[0]


class StructuredAffectiveInteraction(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        dim = int(config["hidden_dim"])
        heads = int(config["num_heads"])
        ffn_dim = int(config.get("ffn_dim", dim * 4))
        dropout = float(config.get("attention_dropout", 0.1))
        depth = int(config.get("sai_layers", 1))
        self.parameter_sharing = str(config.get("sai_parameter_sharing", "none"))
        self.use_factor_id_embeddings = bool(config.get("use_factor_id_embeddings", False))
        self.mbsa_bias_strength = float(config.get("mbsa_bias_strength", 1.0))
        self.mbsa_epsilon = float(config.get("mbsa_epsilon", 1.0e-6))

        if self.parameter_sharing == "none":
            keys = list(AFFECTIVE_NAMES)
        elif self.parameter_sharing == "type":
            keys = ["C", "S", "P"]
        elif self.parameter_sharing == "all":
            keys = ["all"]
        else:
            raise ValueError(
                "model.sai_parameter_sharing must be one of none/type/all, "
                f"got {self.parameter_sharing}"
            )

        self.self_blocks = nn.ModuleDict(
            {
                key: nn.ModuleList(
                    [SelfAttentionBlock(dim, heads, ffn_dim, dropout) for _ in range(depth)]
                )
                for key in keys
            }
        )
        self.cross_blocks = nn.ModuleDict(
            {
                key: nn.ModuleList(
                    [CrossAttentionBlock(dim, heads, ffn_dim, dropout) for _ in range(depth)]
                )
                for key in keys
            }
        )
        if self.use_factor_id_embeddings:
            self.factor_embeddings = nn.ParameterDict(
                {
                    name: nn.Parameter(torch.randn(1, 1, dim) * 0.02)
                    for name in AFFECTIVE_NAMES
                }
            )
        else:
            self.factor_embeddings = None

    def _module_key(self, name: str) -> str:
        if self.parameter_sharing == "none":
            return name
        if self.parameter_sharing == "type":
            return factor_type(name)
        return "all"

    def _self_refine(
        self, factors: dict[str, torch.Tensor], masks: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        refined: dict[str, torch.Tensor] = {}
        for name in AFFECTIVE_NAMES:
            x = factors[name]
            if self.factor_embeddings is not None:
                x = x + self.factor_embeddings[name]
            for block in self.self_blocks[self._module_key(name)]:
                x = block(x, masks[name])
            refined[name] = x
        return refined

    @staticmethod
    def _relevant_pairs(modality: str) -> list[str]:
        return [pair for pair, members in PAIR_MEMBERS.items() if modality in members]

    def refine_only(
        self, factors: dict[str, torch.Tensor], masks: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        return self._self_refine(factors, masks)

    def forward(
        self,
        factors: dict[str, torch.Tensor],
        masks: dict[str, torch.Tensor],
        mbsa_weights: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        refined = self._self_refine(factors, masks)
        modality_index = {"L": 0, "A": 1, "V": 2}
        global_context = {m: refined[f"C_{m}"] for m in MODALITIES}

        # Additive log priors are zero at uniform admission: log(3 * 1/3)=0.
        global_bias = {
            m: self.mbsa_bias_strength
            * torch.log(
                (len(MODALITIES) * mbsa_weights[:, modality_index[m]])
                .clamp_min(self.mbsa_epsilon)
            )
            for m in MODALITIES
        }

        def zeros_for(x: torch.Tensor) -> torch.Tensor:
            return torch.zeros(x.shape[:2], device=x.device, dtype=x.dtype)

        def bias_for(m: str, x: torch.Tensor) -> torch.Tensor:
            return global_bias[m].unsqueeze(1).expand(-1, x.shape[1]).to(
                device=x.device, dtype=x.dtype
            )

        outputs: dict[str, torch.Tensor] = {}
        for name in AFFECTIVE_NAMES:
            if name.startswith("S_"):
                pair = name.split("_", 1)[1]
                m, n = PAIR_MEMBERS[pair]
                ctx_tensors = [
                    refined[name],
                    global_context[m],
                    global_context[n],
                    refined[f"P_{m}"],
                    refined[f"P_{n}"],
                ]
                ctx_masks = [
                    masks[name],
                    masks[f"C_{m}"],
                    masks[f"C_{n}"],
                    masks[f"P_{m}"],
                    masks[f"P_{n}"],
                ]
                ctx_biases = [
                    zeros_for(refined[name]),
                    bias_for(m, global_context[m]),
                    bias_for(n, global_context[n]),
                    zeros_for(refined[f"P_{m}"]),
                    zeros_for(refined[f"P_{n}"]),
                ]
            elif name.startswith("C_"):
                m = name[-1]
                pair_names = [f"S_{p}" for p in self._relevant_pairs(m)]
                ctx_tensors = (
                    [global_context[m]]
                    + [refined[p] for p in pair_names]
                    + [refined[f"P_{m}"]]
                )
                ctx_masks = (
                    [masks[name]]
                    + [masks[p] for p in pair_names]
                    + [masks[f"P_{m}"]]
                )
                ctx_biases = (
                    [bias_for(m, global_context[m])]
                    + [zeros_for(refined[p]) for p in pair_names]
                    + [zeros_for(refined[f"P_{m}"])]
                )
            elif name.startswith("P_"):
                m = name[-1]
                pair_names = [f"S_{p}" for p in self._relevant_pairs(m)]
                ctx_tensors = (
                    [refined[name], global_context[m]]
                    + [refined[p] for p in pair_names]
                )
                ctx_masks = (
                    [masks[name], masks[f"C_{m}"]]
                    + [masks[p] for p in pair_names]
                )
                ctx_biases = (
                    [zeros_for(refined[name]), bias_for(m, global_context[m])]
                    + [zeros_for(refined[p]) for p in pair_names]
                )
            else:
                raise RuntimeError(f"Unknown affective factor name: {name}")

            context, context_mask = concat_sequences(ctx_tensors, ctx_masks)
            context_log_bias = torch.cat(ctx_biases, dim=1)
            x = refined[name]
            for block in self.cross_blocks[self._module_key(name)]:
                x = block(
                    x,
                    masks[name],
                    context,
                    context_mask,
                    context_log_bias=context_log_bias,
                )
            outputs[name] = x
        return outputs
