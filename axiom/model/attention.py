"""Grouped-Query Attention with RoPE and an optional KV cache.

GQA (Ainslie et al., 2023) shares key/value heads across groups of query
heads. It interpolates between multi-head attention (1:1) and multi-query
attention (1 KV head). Fewer KV heads means a smaller cache at generate time.

    scores = softmax( (R_t q) (R_s k)^T / sqrt(d) + causal_mask )
    out    = scores · v
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from axiom.config import ModelConfig
from axiom.model.rope import apply_rope


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat KV heads so they align with query heads. ``x``: (B, T, n_kv, D)."""
    if n_rep == 1:
        return x
    b, t, n_kv, d = x.shape
    x = x[:, :, :, None, :].expand(b, t, n_kv, n_rep, d)
    return x.reshape(b, t, n_kv * n_rep, d)


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_rep
        self.head_dim = cfg.head_dim
        self.dropout = cfg.dropout
        self.wq = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.head_dim, cfg.dim, bias=False)
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        start_pos: int = 0,
        cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.n_heads, self.head_dim)
        k = self.wk(x).view(b, t, self.n_kv_heads, self.head_dim)
        v = self.wv(x).view(b, t, self.n_kv_heads, self.head_dim)

        cos_t = cos[start_pos : start_pos + t]
        sin_t = sin[start_pos : start_pos + t]
        q = apply_rope(q, cos_t, sin_t)
        k = apply_rope(k, cos_t, sin_t)

        if cache is not None:
            k = torch.cat([cache[0], k], dim=1)
            v = torch.cat([cache[1], v], dim=1)
        new_cache = (k, v)

        k_rep = repeat_kv(k, self.n_rep)
        v_rep = repeat_kv(v, self.n_rep)

        # (B, H, T_q, D) x (B, H, T_k, D)
        q = q.transpose(1, 2)
        k_rep = k_rep.transpose(1, 2)
        v_rep = v_rep.transpose(1, 2)

        t_k = k_rep.size(2)
        if cache is None:
            y = F.scaled_dot_product_attention(
                q,
                k_rep,
                v_rep,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            scale = 1.0 / math.sqrt(self.head_dim)
            att = (q @ k_rep.transpose(-2, -1)) * scale
            q_pos = torch.arange(start_pos, start_pos + t, device=x.device)[:, None]
            k_pos = torch.arange(t_k, device=x.device)[None, :]
            att = att.masked_fill(k_pos > q_pos, float("-inf"))
            att = torch.softmax(att, dim=-1)
            y = att @ v_rep

        y = y.transpose(1, 2).contiguous().view(b, t, -1)
        return self.resid_dropout(self.wo(y)), new_cache
