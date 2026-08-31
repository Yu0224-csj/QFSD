from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from qfsd.types import MultimodalBatch, TSDOutput

from .encoders import TextBackbone
from .ops import concat_sequences, ensure_nonempty_mask, masked_mean


MODALITIES: tuple[str, ...] = ("L", "A", "V")
PAIRS: tuple[str, ...] = ("LA", "LV", "AV")
PAIR_MEMBERS: dict[str, tuple[str, str]] = {
    "LA": ("L", "A"),
    "LV": ("L", "V"),
    "AV": ("A", "V"),
}
SUBSPACE_NAMES: tuple[str, ...] = (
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


class ResidualTemporalConvBlock(nn.Module):
    """A lightweight residual temporal-convolution block.

    TSD states that the acoustic and visual streams are encoded with
    independent TCNs, but does not disclose the exact block topology.  This
    implementation keeps that choice configurable and deliberately avoids an
    additional Transformer before tri-subspace factorization.
    """

    def __init__(self, dim: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv1d(
            dim,
            dim,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
            bias=False,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        residual = x
        y = self.norm(x).transpose(1, 2)
        y = self.conv(y).transpose(1, 2)
        y = self.dropout(torch.nn.functional.gelu(y))
        y = residual + y
        return y * mask.unsqueeze(-1).to(y.dtype)


class TSDTemporalEncoder(nn.Module):
    def __init__(self, input_dim: int, config: dict[str, Any], modality: str) -> None:
        super().__init__()
        hidden = int(config["hidden_dim"])
        kernel_cfg = config.get("conv_kernel_size", {})
        kernel = int(kernel_cfg.get(modality, kernel_cfg.get("default", 3)))
        if kernel % 2 == 0:
            kernel += 1
        layers = max(1, int(config.get("tsd_tcn_layers", 1)))
        dropout = float(config.get("input_dropout", 0.1))
        self.input_conv = nn.Conv1d(
            input_dim,
            hidden,
            kernel_size=kernel,
            padding=kernel // 2,
            bias=False,
        )
        self.input_norm = nn.LayerNorm(hidden)
        self.input_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                ResidualTemporalConvBlock(
                    hidden,
                    kernel_size=kernel,
                    dilation=2**index,
                    dropout=dropout,
                )
                for index in range(layers - 1)
            ]
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mask = ensure_nonempty_mask(mask)
        x = self.input_conv(x.transpose(1, 2)).transpose(1, 2)
        x = self.input_dropout(torch.nn.functional.gelu(self.input_norm(x)))
        x = x * mask.unsqueeze(-1).to(x.dtype)
        for block in self.blocks:
            x = block(x, mask)
        return x, mask


class CommonEncoder(nn.Module):
    """Shared two-FC common encoder described in TSD."""

    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SigmoidSubspaceEncoder(nn.Module):
    """One-FC-plus-sigmoid encoder used for pairwise and private spaces."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.proj(x))


@dataclass
class TriSubspaceResult:
    subspaces: dict[str, torch.Tensor]
    masks: dict[str, torch.Tensor]
    directional_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]]


class TriSubspaceFactorizer(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        dim = int(config["hidden_dim"])
        dropout = float(config.get("factor_dropout", 0.1))
        self.common_encoder = CommonEncoder(dim, dropout)
        self.pair_encoders = nn.ModuleDict({pair: SigmoidSubspaceEncoder(dim) for pair in PAIRS})
        self.private_encoders = nn.ModuleDict(
            {modality: SigmoidSubspaceEncoder(dim) for modality in MODALITIES}
        )

    def forward(
        self,
        encoded: dict[str, torch.Tensor],
        masks: dict[str, torch.Tensor],
    ) -> TriSubspaceResult:
        subspaces: dict[str, torch.Tensor] = {}
        subspace_masks: dict[str, torch.Tensor] = {}
        directional_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        for modality in MODALITIES:
            subspaces[f"C_{modality}"] = self.common_encoder(encoded[modality])
            subspaces[f"P_{modality}"] = self.private_encoders[modality](encoded[modality])
            subspace_masks[f"C_{modality}"] = masks[modality]
            subspace_masks[f"P_{modality}"] = masks[modality]

        for pair in PAIRS:
            left, right = PAIR_MEMBERS[pair]
            left_view = self.pair_encoders[pair](encoded[left])
            right_view = self.pair_encoders[pair](encoded[right])
            directional_pairs[pair] = (left_view, right_view)
            subspaces[f"S_{pair}"] = torch.cat([left_view, right_view], dim=1)
            subspace_masks[f"S_{pair}"] = torch.cat([masks[left], masks[right]], dim=1)

        return TriSubspaceResult(
            subspaces=subspaces,
            masks=subspace_masks,
            directional_pairs=directional_pairs,
        )


class TSDDecouplingSupervisor(nn.Module):
    """Shared three-way subspace classifier.

    The paper describes common/sub-shared/private discriminative branches and
    optimizes the log probability of the correct subspace label.  A shared
    three-class MLP is the direct probabilistic implementation of that loss.
    """

    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        hidden = max(16, dim // 2)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TSDSubspaceSelfAttention(nn.Module):
    """Equation (14): SelfAtt(LN(X))."""

    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = ensure_nonempty_mask(mask)
        q = self.norm(x)
        out, _ = self.attn(q, q, q, key_padding_mask=~mask, need_weights=False)
        out = self.dropout(out)
        return out * mask.unsqueeze(-1).to(out.dtype)


class TSDSubspaceCrossAttention(nn.Module):
    """Equations (16)--(18): residual cross-subspace multi-head attention."""

    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.context_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output_norm = nn.LayerNorm(dim)

    def forward(
        self,
        query: torch.Tensor,
        query_mask: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> torch.Tensor:
        query_mask = ensure_nonempty_mask(query_mask)
        context_mask = ensure_nonempty_mask(context_mask)
        q = self.query_norm(query)
        kv = self.context_norm(context)
        out, _ = self.attn(q, kv, kv, key_padding_mask=~context_mask, need_weights=False)
        out = self.output_norm(query + self.dropout(out))
        return out * query_mask.unsqueeze(-1).to(out.dtype)


class SubspaceAwareCrossAttention(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        dim = int(config["hidden_dim"])
        heads = int(config["num_heads"])
        dropout = float(config.get("attention_dropout", 0.1))
        self.gating_temperature = float(config.get("tsd_gating_temperature", 1.0))
        self.self_attention = nn.ModuleDict(
            {name: TSDSubspaceSelfAttention(dim, heads, dropout) for name in SUBSPACE_NAMES}
        )
        self.cross_attention = nn.ModuleDict(
            {name: TSDSubspaceCrossAttention(dim, heads, dropout) for name in SUBSPACE_NAMES}
        )
        gating_hidden = int(config.get("tsd_gating_hidden", dim))
        self.gating_network = nn.Sequential(
            nn.LayerNorm(dim * len(SUBSPACE_NAMES)),
            nn.Linear(dim * len(SUBSPACE_NAMES), gating_hidden),
            nn.GELU(),
            nn.Dropout(float(config.get("output_dropout", 0.1))),
            nn.Linear(gating_hidden, len(SUBSPACE_NAMES)),
        )

    @staticmethod
    def _relevant_pairs(modality: str) -> list[str]:
        return [pair for pair, members in PAIR_MEMBERS.items() if modality in members]

    @staticmethod
    def _pool(
        refined: dict[str, torch.Tensor],
        masks: dict[str, torch.Tensor],
        modality_masks: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        pooled: dict[str, torch.Tensor] = {}
        for name in SUBSPACE_NAMES:
            if name.startswith("S_"):
                pair = name.split("_", 1)[1]
                left, right = PAIR_MEMBERS[pair]
                left_length = modality_masks[left].shape[1]
                left_view = refined[name][:, :left_length]
                right_view = refined[name][:, left_length:]
                pooled[name] = 0.5 * (
                    masked_mean(left_view, modality_masks[left])
                    + masked_mean(right_view, modality_masks[right])
                )
            else:
                pooled[name] = masked_mean(refined[name], masks[name])
        return pooled

    def forward(
        self,
        subspaces: dict[str, torch.Tensor],
        masks: dict[str, torch.Tensor],
        modality_masks: dict[str, torch.Tensor],
    ) -> tuple[
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
    ]:
        refined = {
            name: self.self_attention[name](subspaces[name], masks[name])
            for name in SUBSPACE_NAMES
        }

        enhanced: dict[str, torch.Tensor] = {}
        for name in SUBSPACE_NAMES:
            if name.startswith("S_"):
                pair = name.split("_", 1)[1]
                left, right = PAIR_MEMBERS[pair]
                context_names = [name, f"C_{left}", f"C_{right}", f"P_{left}", f"P_{right}"]
            elif name.startswith("C_"):
                modality = name[-1]
                context_names = [
                    name,
                    *[f"S_{pair}" for pair in self._relevant_pairs(modality)],
                    f"P_{modality}",
                ]
            elif name.startswith("P_"):
                modality = name[-1]
                context_names = [
                    name,
                    *[f"S_{pair}" for pair in self._relevant_pairs(modality)],
                    f"C_{modality}",
                ]
            else:
                raise RuntimeError(f"Unknown TSD subspace: {name}")

            context, context_mask = concat_sequences(
                [refined[item] for item in context_names],
                [masks[item] for item in context_names],
            )
            enhanced[name] = self.cross_attention[name](
                refined[name],
                masks[name],
                context,
                context_mask,
            )

        pooled = self._pool(enhanced, masks, modality_masks)
        gate_input = torch.cat([pooled[name] for name in SUBSPACE_NAMES], dim=1)
        gate_logits = self.gating_network(gate_input)
        weights = torch.softmax(
            gate_logits / max(self.gating_temperature, 1.0e-6),
            dim=1,
        )
        stack = torch.stack([pooled[name] for name in SUBSPACE_NAMES], dim=1)
        fused = torch.sum(weights.unsqueeze(-1) * stack, dim=1)
        return enhanced, pooled, weights, fused


class TSDAnchorModel(nn.Module):
    """Clean-room TSD anchor reconstructed from the published architecture."""

    def __init__(self, config: dict[str, Any], feature_dims: dict[str, int]) -> None:
        super().__init__()
        self.config = config
        model_cfg = config["model"] if "model" in config else config
        hidden = int(model_cfg["hidden_dim"])
        dropout = float(model_cfg.get("factor_dropout", 0.1))
        output_dropout = float(model_cfg.get("output_dropout", 0.1))

        self.text_encoder = TextBackbone(model_cfg, int(feature_dims["L"]))
        self.audio_encoder = TSDTemporalEncoder(int(feature_dims["A"]), model_cfg, "A")
        self.vision_encoder = TSDTemporalEncoder(int(feature_dims["V"]), model_cfg, "V")
        self.modality_projections = nn.ModuleDict(
            {modality: nn.Linear(hidden, hidden) for modality in MODALITIES}
        )
        self.factorizer = TriSubspaceFactorizer(model_cfg)
        self.supervisor = TSDDecouplingSupervisor(hidden, dropout)
        self.saca = SubspaceAwareCrossAttention(model_cfg)
        predictor_hidden = int(model_cfg.get("tsd_predictor_hidden", hidden))
        self.predictor = nn.Sequential(
            nn.Linear(hidden, predictor_hidden),
            nn.GELU(),
            nn.Dropout(output_dropout),
            nn.Linear(predictor_hidden, 1),
        )

    def _encode(
        self,
        batch: MultimodalBatch,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        text, text_mask = self.text_encoder(batch.text, batch.text_mask)
        audio, audio_mask = self.audio_encoder(batch.audio, batch.audio_mask)
        vision, vision_mask = self.vision_encoder(batch.vision, batch.vision_mask)
        raw = {"L": text, "A": audio, "V": vision}
        masks = {"L": text_mask, "A": audio_mask, "V": vision_mask}
        encoded = {
            modality: self.modality_projections[modality](raw[modality])
            * masks[modality].unsqueeze(-1).to(raw[modality].dtype)
            for modality in MODALITIES
        }
        return encoded, masks

    def forward(self, batch: MultimodalBatch, calibration_active: bool = True) -> TSDOutput:
        del calibration_active
        encoded, modality_masks = self._encode(batch)
        factorized = self.factorizer(encoded, modality_masks)

        supervisor_logits: dict[str, torch.Tensor] = {}
        for modality in MODALITIES:
            supervisor_logits[f"C_{modality}"] = self.supervisor(
                masked_mean(factorized.subspaces[f"C_{modality}"], modality_masks[modality])
            )
            supervisor_logits[f"P_{modality}"] = self.supervisor(
                masked_mean(factorized.subspaces[f"P_{modality}"], modality_masks[modality])
            )
        for pair, (left, right) in PAIR_MEMBERS.items():
            left_view, right_view = factorized.directional_pairs[pair]
            supervisor_logits[f"S_{pair}_{left}"] = self.supervisor(
                masked_mean(left_view, modality_masks[left])
            )
            supervisor_logits[f"S_{pair}_{right}"] = self.supervisor(
                masked_mean(right_view, modality_masks[right])
            )

        enhanced, pooled, weights, fused = self.saca(
            factorized.subspaces,
            factorized.masks,
            modality_masks,
        )
        prediction = self.predictor(fused)

        return TSDOutput(
            prediction=prediction,
            final_representation=fused,
            subspace_weights=weights,
            subspace_names=SUBSPACE_NAMES,
            raw_subspaces=factorized.subspaces,
            subspace_masks=factorized.masks,
            directional_pairs=factorized.directional_pairs,
            refined_subspaces=enhanced,
            pooled_subspaces=pooled,
            supervisor_logits=supervisor_logits,
            encoded_modalities=encoded,
            modality_masks=modality_masks,
        )
