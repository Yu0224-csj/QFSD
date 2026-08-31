from __future__ import annotations

import torch
from torch import nn

from .ops import ensure_nonempty_mask


class SelfAttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = ensure_nonempty_mask(mask)
        q = self.norm1(x)
        out, _ = self.attn(q, q, q, key_padding_mask=~mask, need_weights=False)
        x = x + self.drop1(out)
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x * mask.unsqueeze(-1).to(x.dtype)


class CrossAttentionBlock(nn.Module):
    """Pre-normalized cross attention with optional sample-specific key priors.

    ``context_log_bias`` is added to attention logits at key positions. Applying
    MBSA in logit space avoids the cancellation that occurs when a scalar feature
    gate is placed before LayerNorm. Uniform admission produces a zero bias.
    """

    def __init__(self, dim: int, heads: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.heads = int(heads)
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
        )
        self.drop2 = nn.Dropout(dropout)

    def _attention_mask(
        self,
        query: torch.Tensor,
        context_mask: torch.Tensor,
        context_log_bias: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if context_log_bias is None:
            return None
        if context_log_bias.ndim == 3 and context_log_bias.shape[-1] == 1:
            context_log_bias = context_log_bias.squeeze(-1)
        if context_log_bias.ndim != 2:
            raise ValueError(
                "context_log_bias must have shape [batch, context_length], "
                f"got {tuple(context_log_bias.shape)}"
            )
        if context_log_bias.shape != context_mask.shape:
            raise ValueError(
                f"context_log_bias shape {tuple(context_log_bias.shape)} does not match "
                f"context mask {tuple(context_mask.shape)}"
            )

        batch, query_length = query.shape[:2]
        key_length = context_mask.shape[1]
        bias = context_log_bias.to(device=query.device, dtype=query.dtype)
        bias = bias.masked_fill(~context_mask, -1.0e4)
        bias = bias[:, None, :].expand(batch, query_length, key_length)
        return bias.repeat_interleave(self.heads, dim=0)

    def forward(
        self,
        query: torch.Tensor,
        query_mask: torch.Tensor,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        context_log_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query_mask = ensure_nonempty_mask(query_mask)
        context_mask = ensure_nonempty_mask(context_mask)
        q = self.q_norm(query)
        kv = self.kv_norm(context)
        attn_mask = self._attention_mask(q, context_mask, context_log_bias)
        out, _ = self.attn(
            q,
            kv,
            kv,
            key_padding_mask=None if attn_mask is not None else ~context_mask,
            attn_mask=attn_mask,
            need_weights=False,
        )
        query = query + self.drop1(out)
        query = query + self.drop2(self.ffn(self.out_norm(query)))
        return query * query_mask.unsqueeze(-1).to(query.dtype)
