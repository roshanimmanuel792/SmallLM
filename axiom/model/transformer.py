"""Llama-style decoder-only transformer: the Axiom language model."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from axiom.config import ModelConfig
from axiom.model.attention import GroupedQueryAttention
from axiom.model.mlp import SwiGLU
from axiom.model.norm import RMSNorm
from axiom.model.rope import precompute_rope


class TransformerBlock(nn.Module):
    """Pre-norm residual block: x + Attn(RMSNorm(x)), then x + MLP(RMSNorm(x))."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.attn = GroupedQueryAttention(cfg)
        self.mlp_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.mlp = SwiGLU(cfg.dim, cfg.hidden_dim, dropout=cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        start_pos: int = 0,
        cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        h, cache = self.attn(self.attn_norm(x), cos, sin, start_pos=start_pos, cache=cache)
        x = x + h
        x = x + self.mlp(self.mlp_norm(x))
        return x, cache


class AxiomLM(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.apply(self._init_weights)
        # Residual projections are scaled so the sum of N residuals stays O(1).
        for block in self.blocks:
            nn.init.normal_(
                block.attn.wo.weight,
                mean=0.0,
                std=0.02 / math.sqrt(2 * cfg.n_layers),
            )
            nn.init.normal_(
                block.mlp.w_down.weight,
                mean=0.0,
                std=0.02 / math.sqrt(2 * cfg.n_layers),
            )
        cos, sin = precompute_rope(
            cfg.head_dim, cfg.max_seq_len, theta=cfg.rope_theta
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def n_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
        return n

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        start_pos: int = 0,
        caches: list[tuple[torch.Tensor, torch.Tensor] | None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[tuple[torch.Tensor, torch.Tensor]]]:
        """``idx``: (B, T) token ids. Returns logits, optional loss, and KV caches."""
        _b, t = idx.shape
        if start_pos + t > self.cfg.max_seq_len:
            raise ValueError(
                f"sequence length {start_pos + t} exceeds max_seq_len={self.cfg.max_seq_len}"
            )
        x = self.drop(self.tok_emb(idx))
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        if caches is None:
            caches = [None] * len(self.blocks)
        for block, cache in zip(self.blocks, caches):
            x, cache = block(
                x, self.rope_cos, self.rope_sin, start_pos=start_pos, cache=cache
            )
            new_caches.append(cache)
        x = self.norm(x)
        # Weight tying: the LM head is the embedding matrix transposed.
        logits = F.linear(x, self.tok_emb.weight)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-1,
            )
        return logits, loss, new_caches
