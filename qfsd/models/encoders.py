from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .ops import ensure_nonempty_mask, masked_adaptive_pool


class TextBackbone(nn.Module):
    def __init__(self, config: dict[str, Any], input_dim: int) -> None:
        super().__init__()
        self.mode = config.get("text_mode", "features")
        self.hidden_dim = int(config["hidden_dim"])
        self.max_tokens = config.get("max_tokens", {}).get("L")
        self.dropout = nn.Dropout(float(config.get("input_dropout", 0.1)))

        if self.mode == "bert_tokens":
            try:
                from transformers import AutoModel
            except ImportError as exc:
                raise ImportError(
                    "text_mode=bert_tokens requires `pip install -e '.[bert]'`"
                ) from exc
            name = config.get("bert_name", "bert-base-uncased")
            self.bert = AutoModel.from_pretrained(name)
            self.bert.config.output_hidden_states = False
            self.finetune_bert = bool(config.get("finetune_bert", True))
            bert_dim = int(self.bert.config.hidden_size)
            self.projection = nn.Linear(bert_dim, self.hidden_dim)
            self.feature_encoder = None
        elif self.mode == "features":
            self.bert = None
            self.finetune_bert = False
            self.feature_encoder = TemporalFeatureEncoder(input_dim, config, modality="L")
            self.projection = None
        else:
            raise ValueError(f"Unsupported text_mode: {self.mode}")

    def forward(self, text: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mask = ensure_nonempty_mask(mask)
        if self.mode == "bert_tokens":
            input_ids = text[:, 0, :].long()
            attention_mask = text[:, 1, :].long()
            token_type_ids = text[:, 2, :].long()
            kwargs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids,
            }
            if self.finetune_bert:
                hidden = self.bert(**kwargs).last_hidden_state
            else:
                with torch.no_grad():
                    hidden = self.bert(**kwargs).last_hidden_state
            hidden = self.dropout(self.projection(hidden))
            mask = attention_mask.bool()
            return masked_adaptive_pool(hidden, mask, self.max_tokens)
        assert self.feature_encoder is not None
        return self.feature_encoder(text, mask)


class TemporalFeatureEncoder(nn.Module):
    def __init__(self, input_dim: int, config: dict[str, Any], modality: str) -> None:
        super().__init__()
        hidden = int(config["hidden_dim"])
        kernel_cfg = config.get("conv_kernel_size", {})
        kernel = int(kernel_cfg.get(modality, kernel_cfg.get("default", 3)))
        if kernel % 2 == 0:
            kernel += 1
        self.max_tokens = config.get("max_tokens", {}).get(modality)
        self.input_proj = nn.Conv1d(input_dim, hidden, kernel_size=kernel, padding=kernel // 2)
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(float(config.get("input_dropout", 0.1)))
        n_layers = int(config.get("unimodal_layers", 1))
        if n_layers > 0:
            layer = nn.TransformerEncoderLayer(
                d_model=hidden,
                nhead=int(config["num_heads"]),
                dim_feedforward=int(config.get("ffn_dim", hidden * 4)),
                dropout=float(config.get("attention_dropout", 0.1)),
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        else:
            self.encoder = nn.Identity()

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mask = ensure_nonempty_mask(mask)
        x = self.input_proj(x.transpose(1, 2)).transpose(1, 2)
        x = self.dropout(self.norm(torch.nn.functional.gelu(x)))
        if isinstance(self.encoder, nn.TransformerEncoder):
            x = self.encoder(x, src_key_padding_mask=~mask)
        else:
            x = self.encoder(x)
        return masked_adaptive_pool(x, mask, self.max_tokens)


class TokenMLP(nn.Module):
    def __init__(self, dim: int, layers: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        for _ in range(max(1, layers)):
            blocks.extend(
                [
                    nn.Linear(dim, dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.LayerNorm(dim),
                ]
            )
        self.net = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReconstructionDecoder(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim * 5, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
