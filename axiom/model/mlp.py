"""SwiGLU feed-forward block (Shazeer, 2020 — GLU Variants Improve Transformer).

A vanilla MLP is ``W2 gelu(W1 x)``. SwiGLU *gates* the hidden state:

    SwiGLU(x) = W_down( silu(W_gate x) ⊙ (W_up x) )

``silu(z) = z · sigmoid(z)``. The extra projection is worth it: Llama, PaLM,
and Qwen all use some GLU variant. Hidden size is typically ~8/3 dim so the
parameter count stays close to a 4d ReLU MLP (three matrices vs two).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.dropout(self.w_down(gated))
