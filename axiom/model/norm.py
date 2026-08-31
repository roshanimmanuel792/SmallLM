"""Root-mean-square layer normalization (Zhang & Sennrich, 2019).

RMSNorm drops the mean-centering of LayerNorm and only rescales by the RMS.
Llama, PaLM, and most modern SLMs use it: fewer ops, similar quality.

    RMSNorm(x) = x / RMS(x) * γ
    RMS(x)     = sqrt(mean(x²) + ε)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute in float32 for stability when training in lower precision.
        orig_dtype = x.dtype
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(orig_dtype) * self.weight
